//! File-backed sources, before any GPU allocation. All dimensions here
//! follow contiguous-first GGUF order, including Safetensors views.
use super::FORMATS;
use anyhow::{bail, ensure, Context, Result};
use bq_formats::Weights;
use memmap2::Mmap;
use safetensors::{tensor::Dtype, SafeTensors};
use std::borrow::Cow;
use std::{
    collections::HashMap,
    fs::{self, File},
    ops::Range,
    path::{Path, PathBuf},
};
mod catalog;
mod packing;
pub(crate) mod trellis;
use packing::Material;

#[derive(Clone)]
struct Entry {
    file: usize,
    shape: Vec<usize>,
    dtype: Dtype,
    bytes: Range<usize>,
}

pub(crate) struct Checkpoint {
    files: Vec<Mmap>,
    entries: HashMap<String, Entry>,
    catalog: HashMap<String, Material>,
    trellis: HashMap<String, trellis::Projection>,
    quant: serde_json::Value,
    pub(crate) ple: Option<PleHash>,
}

pub(crate) struct PleHash {
    pub sizes: Vec<u64>,
    pub offsets: Vec<u64>,
    pub multiply: Vec<u64>,
}

fn files(dir: &Path, ext: &str) -> Result<Vec<PathBuf>> {
    let mut paths = vec![];
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let p = entry?.path();
        if p.extension().is_some_and(|e| e == ext) {
            paths.push(p);
        }
    }
    paths.sort();
    ensure!(!paths.is_empty(), "no {ext} files in {}", dir.display());
    Ok(paths)
}

impl Checkpoint {
    pub(crate) fn open(dir: &Path) -> Result<Self> {
        Self::from_paths(files(dir, "safetensors")?)
    }
    fn from_paths(paths: Vec<PathBuf>) -> Result<Self> {
        let mut result = Self {
            files: vec![],
            entries: HashMap::new(),
            catalog: HashMap::new(),
            trellis: HashMap::new(),
            quant: serde_json::Value::Null,
            ple: None,
        };
        for p in paths {
            let file = File::open(&p)?;
            ensure!(
                file.metadata()?.is_file(),
                "not a regular file: {}",
                p.display()
            );
            // SAFETY: the model assembly requires immutable, complete files
            // for the lifetime of a session. No mutable mapping is created.
            let map = unsafe { Mmap::map(&file) }?;
            let (len, header) = SafeTensors::read_metadata(&map)
                .with_context(|| format!("invalid {}", p.display()))?;
            for (name, t) in header.tensors() {
                let (start, end) = t.data_offsets;
                let bytes = 8 + len + start..8 + len + end;
                let entry = Entry {
                    file: result.files.len(),
                    shape: t.shape.iter().rev().copied().collect(),
                    dtype: t.dtype,
                    bytes,
                };
                ensure!(
                    result.entries.insert(name.clone(), entry).is_none(),
                    "duplicate tensor {name}"
                );
            }
            result.files.push(map);
        }
        Ok(result)
    }
    pub(crate) fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }
    pub(crate) fn get(&self, name: &str) -> Result<(Dtype, &[usize], &[u8])> {
        let t = self
            .entries
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        Ok((t.dtype, &t.shape, &self.files[t.file][t.bytes.clone()]))
    }
}

pub(crate) enum Source {
    Gguf(Weights),
    Safe(Box<Checkpoint>),
    #[cfg(test)]
    Shapes([usize; 2]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Encoding {
    F32,
    F16,
    Bf16,
    /// An index of the shader's QuantFormat table.
    Blocks(u32),
    /// Number of 32-bit words per 16 x 16 oQh tile.
    Trellis(u32),
    /// llama.cpp's interleaved nibbles, converted on upload.
    Nvfp4,
}

impl Encoding {
    pub fn packed(self, cols: usize) -> Result<u32> {
        Ok(match self {
            Self::Trellis(_) => bail!("trellis weights require their code and sign planes"),
            Self::F32 => bail!("FP32 tensor cannot be used as a packed projection"),
            Self::Bf16 => {
                if cols % 256 == 0 {
                    41
                } else {
                    46
                }
            }
            Self::F16 => {
                if cols % 256 == 0 {
                    42
                } else {
                    47
                }
            }
            Self::Nvfp4 => {
                if cols % 256 == 0 {
                    37
                } else {
                    44
                }
            }
            Self::Blocks(id) => id,
        })
    }
    pub fn stride(self, cols: usize) -> Result<usize> {
        let (block, bytes) = match self {
            Self::F32 => (1, 4),
            Self::Trellis(code) => (64, code as usize),
            Self::Bf16 | Self::F16 => (1, 2),
            Self::Nvfp4 => (64, 36),
            Self::Blocks(id) => {
                let f = FORMATS[id as usize];
                (f.block, f.bytes)
            }
        };
        ensure!(
            cols > 0 && cols.is_multiple_of(block),
            "incomplete quantized block of {block} in {cols} columns"
        );
        (cols / block)
            .checked_mul(bytes)
            .context("row length overflow")
    }
}

/// A range of rows. Fused matrices are split as views without copying.
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a> {
    pub(super) origin: Option<(&'a Weights, &'a str)>,
    pub bytes: &'a [u8],
    pub cols: usize,
    pub rows: usize,
    pub encoding: Encoding,
    stored: Option<(&'a Checkpoint, &'a Material, usize)>,
}

impl<'a> Rows<'a> {
    pub fn new(bytes: &'a [u8], cols: usize, rows: usize, encoding: Encoding) -> Result<Self> {
        ensure!(rows != 0, "empty tensor");
        let n = encoding
            .stride(cols)?
            .checked_mul(rows)
            .context("tensor byte count overflow")?;
        Ok(Self {
            bytes: bytes.get(..n).context("truncated or overlapping tensor")?,
            cols,
            rows,
            encoding,
            origin: None,
            stored: None,
        })
    }
    pub fn range(self, first: usize, count: usize) -> Self {
        assert!(count > 0 && first <= self.rows && count <= self.rows - first);
        let stride = self.bytes.len() / self.rows;
        Self {
            bytes: &self.bytes[first * stride..(first + count) * stride],
            rows: count,
            stored: self.stored.map(|(c, m, r)| (c, m, r + first)),
            ..self
        }
    }
    #[cfg(target_os = "macos")]
    pub(crate) fn mapped(self, gpu: &crate::gpu::Gpu) -> Result<Option<crate::gpu::Buf>> {
        let Some((file, name)) = self.origin else {
            return Ok(None);
        };
        if self.bytes.len() < 8 << 20 {
            return Ok(None);
        }
        // SAFETY: this sysconf selector takes no pointers.
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
        let Some(pages) = file.tensor_view_pages(name, self.bytes, page)? else {
            return Ok(None);
        };
        gpu.map_read_only(pages, self.bytes.len())
    }

    #[cfg(target_os = "macos")]
    pub fn release_hint(self) {
        self.advise(libc::MADV_DONTNEED);
    }
    #[cfg(target_os = "macos")]
    pub fn random_access(self) {
        self.advise(libc::MADV_RANDOM);
    }
    /// Advise only on complete pages wholly contained in this tensor.
    #[cfg(target_os = "macos")]
    fn advise(self, advice: i32) {
        let page = 16384usize;
        let begin = self.bytes.as_ptr() as usize;
        let start = begin.next_multiple_of(page);
        let end = (begin + self.bytes.len()) / page * page;
        if end > start {
            // SAFETY: every byte is inside the still-live read-only file
            // mapping. Both hints preserve the immutable file contents.
            unsafe {
                libc::madvise(start as *mut _, end - start, advice);
            }
        }
    }
    pub fn raw(self) -> Result<Cow<'a, [u8]>> {
        match self.stored {
            None => Ok(Cow::Borrowed(self.bytes)),
            Some((file, m, first)) => m.read(file, first, self.rows),
        }
    }
    pub fn flat(self, cols: usize) -> Result<Self> {
        ensure!(
            self.stored.is_none()
                && matches!(
                    self.encoding,
                    Encoding::F32 | Encoding::F16 | Encoding::Bf16
                )
                && (self.rows * self.cols).is_multiple_of(cols),
            "invalid vector shape"
        );
        Ok(Self {
            cols,
            rows: self.cols * self.rows / cols,
            ..self
        })
    }
    pub fn floats(self) -> Result<Vec<f32>> {
        use bq_tensor::{Kind, Matrix};
        let bytes = self.raw()?;
        if let Encoding::Blocks(id) = self.encoding {
            if FORMATS[id as usize].ggml == u32::MAX {
                return packing::unpack(id, &bytes);
            }
        }
        let kind = match self.encoding {
            Encoding::F32 => Kind::F32,
            Encoding::F16 => Kind::F16,
            Encoding::Bf16 => Kind::BF16,
            Encoding::Nvfp4 => Kind::NvFp4,
            Encoding::Trellis(_) => bail!("trellis weights require a rotated input"),
            Encoding::Blocks(id) => Kind::try_from(FORMATS[id as usize].ggml)?,
        };
        let matrix = Matrix::new(&bytes, kind, self.cols, self.rows)?;
        let mut out = vec![0f32; self.rows * self.cols];
        for (row, values) in out.chunks_exact_mut(self.cols).enumerate() {
            bq_ops::decode_row(matrix, row, values)?;
        }
        ensure!(out.iter().all(|v| v.is_finite()), "non-finite weight");
        Ok(out)
    }
}

impl Source {
    pub fn open(dir: &Path, gguf: bool) -> Result<Self> {
        if gguf {
            let parts = files(dir, "gguf")?;
            let weights = Weights::open(&parts[0])?;
            let h = weights.header();
            let count = if h.has("split.count") {
                h.integer("split.count")? as usize
            } else {
                1
            };
            ensure!(count == parts.len(), "unexpected GGUF shard count");
            Ok(Self::Gguf(weights))
        } else {
            Ok(Self::Safe(Box::new(Checkpoint::open(dir)?)))
        }
    }
    pub fn target(root: &Path, gguf: bool, shape: crate::descriptor::Layout) -> Result<Self> {
        let mut src = Self::open(&root.join("target"), gguf)?;
        if let Self::Safe(ckpt) = &mut src {
            let mut config = crate::descriptor::read(&root.join("config.json"))?;
            ckpt.check_trellis(&config, shape)?;
            ckpt.quant = config["quantization_config"].take();
            ckpt.translate(shape)?;
        }
        Ok(src)
    }
    pub fn adapter(path: &Path) -> Result<Self> {
        Ok(Self::Safe(Box::new(Checkpoint::from_paths(vec![
            path.to_owned()
        ])?)))
    }
    pub fn names(&self) -> impl Iterator<Item = &str> {
        let names = if let Self::Safe(c) = self {
            Some(c.entries.keys())
        } else {
            None
        };
        names.into_iter().flatten().map(String::as_str)
    }
    pub fn gguf(&self) -> bool {
        matches!(self, Self::Gguf(_))
    }
    pub fn has(&self, name: &str) -> bool {
        match self {
            Self::Gguf(m) => m.has_tensor(name),
            Self::Safe(m) => m.catalog.contains_key(name) || m.has(name),
            #[cfg(test)]
            Self::Shapes(_) => {
                name.ends_with("ffn_gate_inp.weight")
                    && (name.starts_with("blk.2.") || name.starts_with("blk.3."))
            }
        }
    }
    pub fn dims(&self, name: &str) -> Result<&[usize]> {
        match self {
            Self::Gguf(m) => m.dimensions(name),
            Self::Safe(m) => match m.catalog.get(name) {
                Some(t) => Ok(&t.shape),
                None => Ok(m.get(name)?.1),
            },
            #[cfg(test)]
            Self::Shapes(table) => Ok(if name == "per_layer_token_embd.weight" {
                table
            } else {
                &[2048, 6144]
            }),
        }
    }
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Rows<'_>> {
        #[cfg(test)]
        if matches!(self, Self::Shapes(_)) {
            return Ok(Rows {
                cols: shape[0],
                rows: shape[1..].iter().product(),
                encoding: Encoding::Bf16,
                bytes: &[],
                origin: None,
                stored: None,
            });
        }
        let dims = self.dims(name)?;
        ensure!(
            shape == dims && !shape.is_empty(),
            "{name}: expected {shape:?}, found {dims:?}"
        );
        let rows = shape[1..]
            .iter()
            .try_fold(1usize, |v, &n| v.checked_mul(n))
            .context("tensor dimensions overflow")?;
        let mut origin = None;
        let (encoding, bytes) = match self {
            #[cfg(test)]
            Self::Shapes(_) => unreachable!(),
            Self::Gguf(m) => {
                let (info, b) = m.tensor_span(name)?;
                origin = Some((m, info.name.as_str()));
                let ty = info.ggml_type;
                let format = match ty {
                    0 => Encoding::F32,
                    1 => Encoding::F16,
                    30 => Encoding::Bf16,
                    40 => Encoding::Nvfp4,
                    _ => Encoding::Blocks(
                        FORMATS
                            .iter()
                            .position(|x| x.ggml != u32::MAX && x.ggml == ty)
                            .with_context(|| format!("unsupported type {ty} for {name}"))?
                            as u32,
                    ),
                };
                (format, b)
            }
            Self::Safe(m) => {
                if let Some(t) = m.catalog.get(name) {
                    return Ok(Rows {
                        bytes: t.bytes(m).unwrap_or_default(),
                        cols: shape[0],
                        rows,
                        encoding: t.encoding,
                        origin: None,
                        stored: if t.bytes(m).is_some() {
                            None
                        } else {
                            Some((m, t, 0))
                        },
                    });
                }
                let (ty, _, b) = m.get(name)?;
                let format = match ty {
                    Dtype::F32 => Encoding::F32,
                    Dtype::F16 => Encoding::F16,
                    Dtype::BF16 => Encoding::Bf16,
                    _ => bail!("unexpected {ty:?} for {name}"),
                };
                (format, b)
            }
        };
        let mut tensor = Rows::new(bytes, shape[0], rows, encoding)
            .with_context(|| format!("invalid {name}"))?;
        tensor.origin = origin;
        Ok(tensor)
    }
}

#[cfg(test)]
mod tests;

impl Source {
    /// Some vision checkpoints store the scales and minima separately.
    /// The vision tower consumes dense BF16 weights, including when a
    /// checkpoint stores the language tower in a different quantization.
    pub(crate) fn vision_matrix(
        &self,
        key: &str,
        cols: usize,
        rows: usize,
        read: bool,
    ) -> Result<Option<Vec<f32>>> {
        let Self::Safe(m) = self else { return Ok(None) };
        let module = key.strip_suffix(".weight").unwrap_or(key);
        if m.has(&format!("{module}.scales")) {
            let matrix = m.matrix(module, cols)?;
            ensure!(matrix.shape == [cols, rows], "invalid vision matrix {key}");
            return if read {
                matrix.floats(m).map(Some)
            } else {
                Ok(Some(vec![]))
            };
        }
        let scale = format!("{key}_scale");
        if !m.has(&scale) {
            return Ok(None);
        }
        let packed = format!("{key}_packed");
        let four = m.has(&packed);
        let (kind, dims, codes) = m.get(if four { &packed } else { key })?;
        let width = if four { cols / 2 } else { cols };
        ensure!(
            cols % 32 == 0 && dims == [width, rows],
            "invalid quantized vision matrix {key}"
        );
        let coeff = |name: &str| -> Result<Vec<f32>> {
            let e = m.entry(name)?;
            ensure!(
                e.shape == [cols / 32, rows] && e.dtype == Dtype::F16,
                "invalid vision scale {name}"
            );
            if read {
                e.floats(m)
            } else {
                Ok(vec![])
            }
        };
        let scales = coeff(&scale)?;
        let mut out = if read {
            Vec::with_capacity(cols * rows)
        } else {
            Vec::new()
        };
        if four {
            ensure!(kind == Dtype::U8, "invalid vision INT4 type");
            let minima = coeff(&format!("{key}_min"))?;
            if !read {
                return Ok(Some(out));
            }
            for (j, &x) in codes.iter().enumerate() {
                for v in [x & 15, x >> 4] {
                    out.push(minima[j / 16] + f32::from(v) * scales[j / 16]);
                }
            }
        } else {
            ensure!(kind == Dtype::I8, "invalid vision INT8 type");
            if !read {
                return Ok(Some(out));
            }
            out.extend(
                codes
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| f32::from(v as i8) * scales[j / 32]),
            );
        }
        Ok(Some(out))
    }
}
