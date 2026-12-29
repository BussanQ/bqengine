//! Discover a GGUF split by its numbered first shard. Only the tensor being used is sliced.
use super::{Gguf, Reader};
use anyhow::{bail, ensure, Context, Result};
use bq_tensor::{Kind, Matrix};
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
use std::sync::Arc;

impl<T: AsRef<[u8]>> Gguf<T> {
    fn field(&self, key: &str) -> Result<(u32, Reader<'_>)> {
        let &(ty, start, end) = self
            .fields
            .get(key)
            .with_context(|| format!("missing metadata: {key}"))?;
        Ok((ty, Reader(&self.storage.as_ref()[start..end])))
    }
    pub fn has(&self, key: &str) -> bool {
        self.fields.contains_key(key)
    }

    pub fn integer(&self, key: &str) -> Result<u64> {
        let (ty, mut r) = self.field(key)?;
        r.integer(ty).with_context(|| format!("reading {key}"))
    }
    pub fn real(&self, key: &str) -> Result<f32> {
        let (ty, mut r) = self.field(key)?;
        ensure!(ty == 6, "expected FLOAT32 for {key}");
        Ok(f32::from_bits(r.u32()?))
    }
    pub fn text(&self, key: &str) -> Result<&str> {
        let (ty, mut r) = self.field(key)?;
        ensure!(ty == 8, "expected string for {key}");
        r.string()
    }
    pub fn raw(&self, key: &str) -> Result<&[u8]> {
        Ok(self.field(key)?.1 .0)
    }
    fn array(&self, key: &str) -> Result<(u32, usize, Reader<'_>)> {
        let (t, mut r) = self.field(key)?;
        ensure!(t == 9, "expected array for {key}");
        let ty = r.u32()?;
        let count = r.size()?;
        ensure!(
            count <= 1_000_000 && count <= r.0.len(),
            "unreasonable array size for {key}"
        );
        Ok((ty, count, r))
    }
    pub fn strings(&self, key: &str) -> Result<Vec<&str>> {
        let (ty, count, mut r) = self.array(key)?;
        ensure!(ty == 8, "expected string array for {key}");
        (0..count).map(|_| r.string()).collect()
    }
    pub fn integers(&self, key: &str) -> Result<Vec<u64>> {
        let (ty, count, mut r) = self.array(key)?;
        (0..count).map(|_| r.integer(ty)).collect()
    }

    fn flat(&self, i: usize) -> Result<Matrix<'_>> {
        let info = &self.tensors[i];
        let cols = info.dimensions[0];
        let rows = info.dimensions[1..]
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .context("tensor row count overflow")?;
        let kind = Kind::try_from(info.ggml_type)?;
        let bytes = self.storage.as_ref();
        let end = self.tensors.get(i + 1).map_or(bytes.len(), |t| t.offset);
        let len = kind
            .stride(cols)?
            .checked_mul(rows)
            .context("tensor length overflow")?;
        ensure!(
            len <= end - info.offset,
            "truncated or overlapping tensor {}",
            info.name
        );
        Matrix::new(&bytes[info.offset..info.offset + len], kind, cols, rows)
    }

    pub fn matrix(&self, name: &str, expert: Option<usize>) -> Result<Matrix<'_>> {
        let i = self
            .tensors
            .iter()
            .position(|t| t.name == name)
            .with_context(|| format!("tensor {name} not found"))?;
        let m = self.flat(i)?;
        match (self.tensors[i].dimensions.as_slice(), expert) {
            ([_, _], None) => Ok(m),
            ([_, _], Some(_)) => bail!("{name} is a matrix; omit --expert"),
            ([_, _, _], None) => bail!("{name} is an expert stack; specify --expert"),
            ([cols, rows, count], Some(n)) => {
                ensure!(n < *count, "expert {n} out of range 0..{count}");
                let size = m.bytes().len() / count;
                Matrix::new(&m.bytes()[size * n..size * (n + 1)], m.kind(), *cols, *rows)
            }
            _ => bail!("{name} is not a matrix or expert stack"),
        }
    }
}

pub(super) fn file_identity(path: &Path, key: &mut DefaultHasher) -> Result<()> {
    let meta = path.metadata()?;
    path.canonicalize()?.hash(key);
    meta.len().hash(key);
    meta.modified()?.hash(key);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.dev().hash(key);
        meta.ino().hash(key);
        meta.ctime().hash(key);
        meta.ctime_nsec().hash(key);
    }
    Ok(())
}

/// A read-only, whole-page view that keeps the underlying GGUF mmap alive.
/// Only the requested tensor within the span is a validated matrix.
pub struct WeightPages {
    shard: Arc<Gguf>,
    span: std::ops::Range<usize>,
    offset: usize,
}

impl WeightPages {
    pub fn bytes(&self) -> &[u8] {
        &self.shard.storage[self.span.clone()]
    }
    pub fn tensor_offset(&self) -> usize {
        self.offset
    }
}

pub struct Weights {
    shards: Vec<Arc<Gguf>>,
    index: HashMap<String, (usize, usize)>,
    identity: u64,
}

impl Weights {
    pub fn open(path: &Path) -> Result<Self> {
        let first = Gguf::open(path)?;
        let count = if first.has("split.count") {
            first.integer("split.count")?
        } else {
            1
        };
        ensure!((1..=128).contains(&count), "invalid split count {count}");
        let mut paths = vec![path.to_owned()];
        if count > 1 {
            let name = path
                .file_name()
                .and_then(|f| f.to_str())
                .context("invalid shard name")?;
            let prefix = name
                .strip_suffix(&format!("-00001-of-{count:05}.gguf"))
                .context("open the first GGUF shard (-00001-of-...)")?;
            for i in 2..=count {
                paths.push(path.with_file_name(format!("{prefix}-{i:05}-of-{count:05}.gguf")));
            }
        }
        let mut shards = vec![Arc::new(first)];
        let mut index = HashMap::new();
        let mut key = DefaultHasher::new();
        for (n, path) in paths.iter().enumerate() {
            if n > 0 {
                shards.push(Arc::new(Gguf::open(path)?));
            }
            let shard = &shards[n];
            if count > 1 {
                ensure!(
                    shard.integer("split.no")? == n as u64
                        && shard.integer("split.count")? == count
                        && shard.integer("split.tensors.count")?
                            == shards[0].integer("split.tensors.count")?,
                    "inconsistent GGUF shard {}",
                    n + 1
                );
                if let Some(arch) = shard.architecture.as_ref() {
                    ensure!(
                        Some(arch) == shards[0].architecture.as_ref(),
                        "mismatched shard architecture"
                    );
                }
            }
            for (i, t) in shard.tensors().iter().enumerate() {
                ensure!(
                    index.insert(t.name.clone(), (n, i)).is_none(),
                    "duplicate tensor {} across shards",
                    t.name
                );
            }
            // Cache identity for immutable local weights, not a content signature.
            file_identity(path, &mut key)?;
        }
        if count > 1 {
            ensure!(
                shards[0].integer("split.tensors.count")? == index.len() as u64,
                "incomplete tensor set"
            );
        }
        Ok(Self {
            shards,
            index,
            identity: key.finish(),
        })
    }
    pub fn header(&self) -> &Gguf {
        &self.shards[0]
    }
    pub fn identity(&self) -> u64 {
        self.identity
    }
    pub fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
    pub fn dimensions(&self, name: &str) -> Result<&[usize]> {
        let &(n, i) = self
            .index
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        Ok(&self.shards[n].tensors[i].dimensions)
    }
    /// Return a page-aligned view only if the complete pages belong to this
    /// file. The caller can use a regular copy for an unpadded final tensor.
    pub fn tensor_pages(&self, name: &str, page: usize) -> Result<Option<WeightPages>> {
        ensure!(page.is_power_of_two(), "invalid page size");
        let &(n, i) = self
            .index
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let shard = &self.shards[n];
        let matrix = shard.flat(i)?;
        let start = shard.tensors[i].offset;
        let first = start / page * page;
        let Some(end) = (start + matrix.bytes().len()).checked_next_multiple_of(page) else {
            return Ok(None);
        };
        if end > shard.storage.len() || !shard.storage.as_ptr().addr().is_multiple_of(page) {
            return Ok(None);
        }
        Ok(Some(WeightPages {
            shard: shard.clone(),
            span: first..end,
            offset: start - first,
        }))
    }

    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Matrix<'_>> {
        let &(n, i) = self
            .index
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let s = &self.shards[n];
        ensure!(
            s.tensors[i].dimensions == shape,
            "{name}: expected {shape:?}, got {:?}",
            s.tensors[i].dimensions
        );
        s.flat(i).with_context(|| format!("loading {name}"))
    }
}
