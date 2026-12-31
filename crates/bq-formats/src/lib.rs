//! Index little-endian GGUF v3 files without loading weights into a second buffer.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use bq_tensor::Q4KMatrix;
use memmap2::Mmap;

#[cfg(target_os = "macos")]
mod draft;
#[cfg(target_os = "macos")]
pub use draft::{DFlash2, DraftTarget};
mod reader;
mod weights;
use reader::Reader;
pub use weights::{WeightPages, Weights};

const GGML_TYPE_Q4_K: u32 = 12;

#[derive(Debug)]
pub struct TensorInfo {
    pub name: String,
    /// GGML order: contiguous columns first, then rows and optional experts.
    pub dimensions: Vec<usize>,
    pub ggml_type: u32,
    offset: usize,
}

impl TensorInfo {
    pub fn is_q4_k(&self) -> bool {
        self.ggml_type == GGML_TYPE_Q4_K
    }
}

pub struct Gguf<T = Mmap> {
    pub architecture: Option<String>,
    tensors: Vec<TensorInfo>,
    fields: HashMap<String, (u32, usize, usize)>,
    storage: T,
}

impl Gguf<Mmap> {
    /// Only use immutable, fully downloaded model files. Do not truncate or
    /// modify a file while it is mapped.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_shard(path).map(|(map, _)| map)
    }

    fn open_shard(path: &Path) -> Result<(Self, File)> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        ensure!(file.metadata()?.is_file(), "expected a regular GGUF file");
        // SAFETY: the model is opened read-only and must remain immutable as documented above.
        let map = unsafe { Mmap::map(&file) }.context("mapping GGUF weights")?;
        let map = Self::parse(map).with_context(|| format!("parsing {}", path.display()))?;
        Ok((map, file))
    }
}

impl<T: AsRef<[u8]>> Gguf<T> {
    pub fn parse(storage: T) -> Result<Self> {
        let bytes = storage.as_ref();
        let mut r = Reader(bytes);
        ensure!(r.take(4)? == b"GGUF", "not a GGUF file");
        let version = r.u32()?;
        ensure!(
            version == 3,
            "expected little-endian GGUF v3, got version {version}"
        );
        let tensor_count = r.size()?;
        let metadata_count = r.size()?;
        let mut architecture = None;
        let mut alignment = 32;
        let mut fields = HashMap::new();
        for _ in 0..metadata_count {
            let key = r.string()?;
            let ty = r.u32()?;
            let start = bytes.len() - r.0.len();
            match key {
                "general.alignment" => {
                    ensure!(ty == 4, "general.alignment must be UINT32");
                    alignment = r.u32()? as usize;
                    ensure!(
                        alignment > 0 && alignment % 8 == 0,
                        "invalid alignment {alignment}"
                    );
                }
                "general.architecture" => {
                    ensure!(ty == 8, "general.architecture must be a string");
                    let name = r.string()?;
                    ensure!(name.len() <= 256, "invalid architecture name");
                    architecture = Some(name.to_owned());
                }
                _ => r.skip_values(ty, 1, 0)?,
            }
            // Store ranges, not an owned copy of the tokenizer or other large arrays.
            ensure!(
                fields
                    .insert(key.to_owned(), (ty, start, bytes.len() - r.0.len()))
                    .is_none(),
                "duplicate metadata key {key}"
            );
        }

        ensure!(tensor_count <= r.0.len() / 32, "truncated tensor directory");
        let mut tensors = Vec::new();
        let mut names = HashSet::new();
        for _ in 0..tensor_count {
            let name = r.string()?;
            ensure!(
                !name.is_empty() && name.len() <= 64,
                "invalid GGUF tensor name"
            );
            ensure!(names.insert(name), "duplicate tensor {name}");
            let rank = r.u32()?;
            ensure!((1..=4).contains(&rank), "invalid rank {rank} for {name}");
            let mut dimensions = Vec::new();
            for _ in 0..rank {
                let dim = r.size()?;
                ensure!(dim > 0, "zero dimension in {name}");
                dimensions.push(dim);
            }
            let ggml_type = r.u32()?;
            let offset = r.size()?;
            ensure!(offset % alignment == 0, "unaligned tensor {name}");
            tensors.push(TensorInfo {
                name: name.to_owned(),
                dimensions,
                ggml_type,
                offset,
            });
        }
        drop(names);

        // Tensor offsets are relative to the aligned end of the directory, not the file.
        let header = bytes.len() - r.0.len();
        let padding = (alignment - header % alignment) % alignment;
        let base = header
            .checked_add(padding)
            .context("GGUF data offset overflow")?;
        for t in &mut tensors {
            t.offset = base
                .checked_add(t.offset)
                .context("tensor offset overflow")?;
            ensure!(t.offset < bytes.len(), "{} starts beyond EOF", t.name);
        }
        tensors.sort_unstable_by_key(|t| t.offset);
        for (i, t) in tensors.iter().enumerate() {
            let end = tensors.get(i + 1).map_or(bytes.len(), |next| next.offset);
            ensure!(t.offset < end, "duplicate tensor offset at {}", t.name);
            // Mixed-quantization GGUFs may contain types we cannot execute. Use
            // their offsets as boundaries, never guess their block sizes.
            if t.is_q4_k() {
                let rows = t.dimensions[1..]
                    .iter()
                    .try_fold(1usize, |n, &d| n.checked_mul(d))
                    .context("Q4_K dimension overflow")?;
                let len = Q4KMatrix::byte_len(rows, t.dimensions[0])?;
                ensure!(
                    len <= end - t.offset,
                    "truncated or overlapping tensor {}",
                    t.name
                );
            }
        }
        Ok(Self {
            architecture,
            tensors,
            fields,
            storage,
        })
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Borrow just the requested matrix, not the entire stack of MoE experts.
    pub fn q4_k_matrix(&self, name: &str, expert: Option<usize>) -> Result<Q4KMatrix<'_>> {
        let t = self
            .tensors
            .iter()
            .find(|t| t.name == name)
            .with_context(|| format!("tensor {name} not found"))?;
        ensure!(
            t.is_q4_k(),
            "{name} has GGML type {}, expected Q4_K (12)",
            t.ggml_type
        );
        let (cols, rows, index) = match (t.dimensions.as_slice(), expert) {
            (&[cols, rows], None) => (cols, rows, 0),
            (&[_, _], Some(_)) => bail!("{name} is a matrix; omit --expert"),
            (&[cols, rows, count], Some(i)) => {
                ensure!(i < count, "expert {i} out of range 0..{count}");
                (cols, rows, i)
            }
            (&[_, _, _], None) => bail!("{name} is an expert stack; specify --expert"),
            _ => bail!("{name} is not a matrix or expert stack"),
        };
        // parse() already checked the full stack length and its file bounds.
        let len = Q4KMatrix::byte_len(rows, cols)?;
        let start = t.offset + index * len;
        Q4KMatrix::new(&self.storage.as_ref()[start..start + len], rows, cols)
    }
}

#[cfg(test)]
mod tests;
