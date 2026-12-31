// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 SafetensorsImage and GgufPreparation.
//! Normalize checkpoint storage into the block order consumed by the
//! same Metal repacker as GGUF. A part is a view into one mapped shard,
//! not an owned copy of a layer. Giant expert banks stay file-backed.
use super::{Checkpoint, Encoding, Entry, Rows, FORMATS};
use anyhow::{bail, ensure, Context, Result};
use half::{bf16, f16};
use safetensors::Dtype;
use std::{borrow::Cow, sync::Arc};

mod integer;
use integer::Integer;

pub(super) struct Material {
    pub shape: Vec<usize>,
    pub encoding: Encoding,
    parts: Vec<Part>,
}
struct Part {
    first: usize,
    rows: usize,
    data: Arc<Plane>,
}
enum Plane {
    Mapped(Entry),
    Owned(Vec<u8>),
    Quant { codes: Entry, unit: Unit },
    Integer(Integer),
    Trellis(super::trellis::Projection),
    Window { tensor: Arc<Material>, index: usize },
}
enum Unit {
    Affine {
        scale: Entry,
        bias: Entry,
    },
    Fractional {
        scale: Entry,
        offset: Entry,
    },
    Mx(Entry),
    Nv {
        scale: Entry,
        global: Vec<f32>,
        every: usize,
    },
    Fp8 {
        scales: Vec<f32>,
        every: usize,
        blocks: usize,
    },
}

fn format(name: &str) -> Result<Encoding> {
    let id = FORMATS
        .iter()
        .position(|x| x.name == name)
        .with_context(|| format!("unsupported packed format {name}"))?;
    Ok(Encoding::Blocks(id as u32))
}
fn count(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n != 0)
        .context("invalid weight dimensions")
}
fn widen(v: [u8; 2], kind: Dtype) -> f32 {
    if kind == Dtype::F16 {
        f16::from_le_bytes(v).to_f32()
    } else {
        bf16::from_le_bytes(v).to_f32()
    }
}
fn e4m3(byte: u8) -> f32 {
    let exponent = (byte >> 3) & 15;
    let fraction = (byte & 7) as f32;
    let sign = if byte & 128 == 0 { 1. } else { -1. };
    if byte & 127 == 127 {
        return f32::NAN;
    }
    sign * if exponent == 0 {
        fraction / 512.
    } else {
        (8. + fraction) * f32::from_bits((exponent as u32 + 117) << 23)
    }
}
fn require_finite(values: Vec<f32>) -> Result<Vec<f32>> {
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "non-finite checkpoint values"
    );
    Ok(values)
}

impl Entry {
    fn types(&self, kinds: &[Dtype]) -> Result<()> {
        ensure!(
            kinds.contains(&self.dtype),
            "expected {kinds:?}, found {:?}",
            self.dtype
        );
        Ok(())
    }
    fn verify(&self, dims: &[usize], types: &[Dtype]) -> Result<()> {
        self.types(types)?;
        ensure!(
            self.shape == dims,
            "expected dimensions {dims:?}, found {:?}",
            self.shape
        );
        Ok(())
    }
    fn bytes<'a>(&self, ckpt: &'a Checkpoint) -> &'a [u8] {
        &ckpt.files[self.file][self.bytes.clone()]
    }
    pub(super) fn floats(&self, ckpt: &Checkpoint) -> Result<Vec<f32>> {
        let data = self.bytes(ckpt);
        require_finite(match self.dtype {
            Dtype::F32 => data
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
            Dtype::F16 | Dtype::BF16 => data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| widen([b[0], b[1]], self.dtype))
                .collect(),
            Dtype::F8_E4M3 => data.iter().map(|&v| e4m3(v)).collect(),
            kind => bail!("unexpected {kind:?} floating-point tensor"),
        })
    }
}
impl Checkpoint {
    pub(super) fn entry(&self, key: &str) -> Result<Entry> {
        self.entries
            .get(key)
            .cloned()
            .with_context(|| format!("missing tensor {key}"))
    }
    pub(super) fn holds(&self, module: &str) -> bool {
        self.trellis.contains_key(module)
            || [".weight", ".weight_packed", ".qweight", "_weight", ""]
                .iter()
                .any(|suffix| self.has(&format!("{module}{suffix}")))
    }
    /// Resolve the source module and validate the leading dimensions
    /// before accepting its quantization side tensors.
    pub(super) fn matrix(&self, module: &str, cols: usize) -> Result<Material> {
        self.material(module, cols)
            .with_context(|| format!("checkpoint module {module}"))
    }
    fn material(&self, module: &str, cols: usize) -> Result<Material> {
        use Dtype::*;
        if let Some(t) = self.trellis.get(module) {
            ensure!(t.columns == cols, "trellis input width mismatch");
            let mut dims = vec![cols, t.rows];
            if t.experts > 1 {
                dims.push(t.experts);
            }
            return Material::new(dims, Encoding::Trellis(t.code), Plane::Trellis(t.clone()));
        }
        let key = |tail: &str| format!("{module}{tail}");
        let load = |tail: &str| self.entry(&key(tail));
        let has = |tail: &str| self.has(&key(tail));
        let suffix = [".weight", ".weight_packed", ".qweight", "_weight", ""]
            .into_iter()
            .find(|s| has(s))
            .context("missing projection")?;
        let codes = load(suffix)?;
        ensure!(
            (2..=3).contains(&codes.shape.len()) && cols > 0,
            "invalid matrix shape {:?}",
            codes.shape
        );
        if codes.dtype == I32 {
            return Integer::load(self, module, cols, codes, suffix == ".qweight");
        }
        let mut shape = codes.shape.clone();
        let rows = count(&shape[1..])?;
        let stored = shape[0];
        shape[0] = cols;
        let dims = |width: usize| {
            let mut d = shape.clone();
            d[0] = width;
            d
        };
        if matches!(codes.dtype, F16 | BF16 | F32) {
            ensure!(stored == cols, "expected {cols} columns, found {stored}");
            return Material::plain(codes, shape);
        }
        ensure!(cols % 32 == 0 && stored > 0, "invalid packed width");
        let mx_scale = if suffix == "_weight" {
            "_weight_scale"
        } else {
            ".weight_scale"
        };
        let mlx = codes.dtype == U32;
        let scale = load(if mlx {
            ".scales"
        } else if has(".weight_scale_inv") {
            ".weight_scale_inv"
        } else {
            mx_scale
        })?;
        let n = scale.shape.first().copied().unwrap_or(1);
        let bits = stored * codes.dtype.bitsize() / cols;
        let (name, unit) = if mlx && matches!(scale.dtype, BF16 | F16) {
            ensure!(
                n > 0 && cols.is_multiple_of(n) && stored * 32 == bits * cols,
                "invalid MLX group count"
            );
            let bias = load(".biases")?;
            scale.verify(&dims(n), &[BF16, F16])?;
            bias.verify(&dims(n), &[scale.dtype])?;
            (
                format!("af{bits}g{}", cols / n),
                Unit::Affine { scale, bias },
            )
        } else if has(".weight_offset") {
            let offset = load(".weight_offset")?;
            codes.verify(&dims(cols / 2), &[U8])?;
            scale.verify(&dims(cols / 256), &[F16])?;
            offset.verify(&dims(cols / 256), &[F16])?;
            ("q4k".into(), Unit::Fractional { scale, offset })
        } else if matches!(scale.dtype, U8 | F8_E8M0) && n == cols / 32 {
            ensure!(
                matches!(bits, 4 | 8) && bits * cols == stored * codes.dtype.bitsize(),
                "invalid MX data size"
            );
            codes.types(&[U32, U8, F8_E4M3])?;
            scale.verify(&dims(n), &[U8, F8_E8M0])?;
            (format!("mxfp{bits}"), Unit::Mx(scale))
        } else if matches!(codes.dtype, U8 | U32) && n == cols / 16 {
            ensure!(
                stored * codes.dtype.bitsize() == 4 * cols,
                "invalid NVFP4 payload"
            );
            scale.verify(&dims(n), &[F8_E4M3, U8])?;
            let mut global = vec![1.];
            for (key, divisor, reciprocal) in [
                (".global_scale", 2688., false),
                (".weight_scale_2", 1., false),
                (".weight_global_scale", 1., true),
                ("_weight_scale_2", 1., false),
            ] {
                if has(key) {
                    global = load(key)?.floats(self)?;
                    for v in &mut global {
                        *v = if reciprocal { v.recip() } else { *v / divisor };
                        ensure!(v.is_finite() && *v > 0., "invalid global scale");
                    }
                    break;
                }
            }
            ensure!(
                global.len() == 1 || Some(&global.len()) == shape.get(2),
                "invalid per-expert scale count"
            );
            let every = rows / global.len();
            (
                if cols % 256 == 0 { "nvfp4" } else { "nvfp464" }.into(),
                Unit::Nv {
                    scale,
                    global,
                    every,
                },
            )
        } else if codes.dtype == F8_E4M3 && stored == cols {
            scale.types(&[F32, BF16, F16])?;
            let scales = scale.floats(self)?;
            let (every, blocks) = if scales.len() == 1 {
                (rows, 1)
            } else if scales.len() == rows {
                (1, 1)
            } else {
                ensure!(
                    cols % 128 == 0 && scales.len() == rows.div_ceil(128) * (cols / 128),
                    "invalid FP8 scale grid"
                );
                (128, cols / 128)
            };
            (
                if cols % 256 == 0 && blocks == 1 {
                    "fp8"
                } else {
                    "fp8128"
                }
                .into(),
                Unit::Fp8 {
                    scales,
                    every,
                    blocks,
                },
            )
        } else {
            bail!(
                "unrecognized packed weight {:?}, scale {:?}",
                codes.dtype,
                scale.dtype
            )
        };
        Material::new(shape, format(&name)?, Plane::Quant { codes, unit })
    }
}

impl Material {
    fn new(shape: Vec<usize>, encoding: Encoding, data: Plane) -> Result<Self> {
        let rows = count(&shape[1..])?;
        encoding
            .stride(shape[0])?
            .checked_mul(rows)
            .context("weight size overflow")?;
        Ok(Self {
            shape,
            encoding,
            parts: vec![Part {
                first: 0,
                rows,
                data: Arc::new(data),
            }],
        })
    }
    pub(super) fn values(shape: Vec<usize>, values: Vec<f32>) -> Result<Self> {
        ensure!(
            count(&shape)? == values.len(),
            "invalid vector length for {shape:?}"
        );
        let values = require_finite(values)?;
        Self::new(
            shape,
            Encoding::F32,
            Plane::Owned(bytemuck::cast_slice(&values).to_vec()),
        )
    }
    pub(super) fn plain(entry: Entry, shape: Vec<usize>) -> Result<Self> {
        ensure!(
            count(&entry.shape)? == count(&shape)?,
            "expected {shape:?}, found {:?}",
            entry.shape
        );
        let enc = match entry.dtype {
            Dtype::BF16 => Encoding::Bf16,
            Dtype::F16 => Encoding::F16,
            Dtype::F32 => Encoding::F32,
            _ => bail!("expected floating-point values"),
        };
        Self::new(shape, enc, Plane::Mapped(entry))
    }
    /// Inkling stores gate and up in alternating rows of each expert.
    pub(super) fn alternate(self) -> Result<[Self; 2]> {
        let mut shape = self.shape.clone();
        ensure!(shape[1] % 2 == 0, "incomplete gate/up pair");
        shape[1] /= 2;
        let encoding = self.encoding;
        let tensor = Arc::new(self);
        let part = |index| {
            Self::new(
                shape.clone(),
                encoding,
                Plane::Window {
                    tensor: tensor.clone(),
                    index,
                },
            )
        };
        Ok([part(0)?, part(1)?])
    }
    pub(super) fn join(parts: Vec<Self>, shape: Vec<usize>) -> Result<Self> {
        let encoding = parts.first().context("missing checkpoint shards")?.encoding;
        let mut rows = 0usize;
        let mut combined = Vec::new();
        for m in parts {
            ensure!(
                encoding == m.encoding && shape[0] == m.shape[0],
                "mixed storage in one weight bank"
            );
            for part in m.parts {
                rows = rows.checked_add(part.rows).context("row count overflow")?;
                combined.push(part);
            }
        }
        ensure!(
            rows == count(&shape[1..])?,
            "invalid total rows {rows} for {shape:?}"
        );
        Ok(Self {
            shape,
            encoding,
            parts: combined,
        })
    }
    pub(super) fn slice(&self, first: usize, rows: usize) -> Result<Self> {
        let parts = self
            .window(first, rows)?
            .map(|(part, first, rows)| Part {
                first,
                rows,
                data: Arc::clone(&part.data),
            })
            .collect();
        Ok(Self {
            shape: vec![self.shape[0], rows],
            encoding: self.encoding,
            parts,
        })
    }
    fn window(
        &self,
        first: usize,
        rows: usize,
    ) -> Result<impl Iterator<Item = (&Part, usize, usize)>> {
        let end = first.checked_add(rows).context("row range overflow")?;
        ensure!(
            rows > 0 && end <= count(&self.shape[1..])?,
            "row range outside tensor"
        );
        let mut pos = 0;
        Ok(self.parts.iter().filter_map(move |part| {
            let at = pos;
            pos += part.rows;
            let start = first.max(at);
            let stop = end.min(pos);
            (stop > start).then(|| (part, part.first + start - at, stop - start))
        }))
    }
    pub(super) fn bytes<'a>(&'a self, ckpt: &'a Checkpoint) -> Option<&'a [u8]> {
        let [part] = &self.parts[..] else {
            return None;
        };
        let raw = match &*part.data {
            Plane::Mapped(e) => e.bytes(ckpt),
            Plane::Owned(data) => data,
            _ => return None,
        };
        let stride = self.encoding.stride(self.shape[0]).ok()?;
        Some(&raw[part.first * stride..(part.first + part.rows) * stride])
    }
    pub(super) fn read<'a>(
        &'a self,
        c: &'a Checkpoint,
        first: usize,
        rows: usize,
    ) -> Result<Cow<'a, [u8]>> {
        let cols = self.shape[0];
        let stride = self.encoding.stride(cols)?;
        if let Some(raw) = self.bytes(c) {
            return Ok(Cow::Borrowed(&raw[first * stride..(first + rows) * stride]));
        }
        let mut result = vec![0u8; stride * rows];
        let mut at = 0;
        for (part, start, n) in self.window(first, rows)? {
            let dst = &mut result[at..at + n * stride];
            match &*part.data {
                Plane::Mapped(e) => {
                    dst.copy_from_slice(&e.bytes(c)[start * stride..(start + n) * stride])
                }
                Plane::Owned(bytes) => {
                    dst.copy_from_slice(&bytes[start * stride..(start + n) * stride])
                }
                Plane::Quant { codes, unit } => {
                    let Encoding::Blocks(id) = self.encoding else {
                        unreachable!()
                    };
                    let f = FORMATS[id as usize];
                    let groups = cols / f.block;
                    unit.pack(c, codes, groups, start, dst, f)?;
                }
                Plane::Trellis(_) => bail!("trellis tensor is not an ordinary weight plane"),
                Plane::Integer(data) => data.pack(c, start, dst)?,
                Plane::Window { tensor, index } => {
                    let source = tensor.read(c, 2 * start, 2 * n)?;
                    let offset = *index * stride;
                    for (row, pair) in dst
                        .chunks_exact_mut(stride)
                        .zip(source.chunks_exact(2 * stride))
                    {
                        row.copy_from_slice(&pair[offset..offset + stride]);
                    }
                }
            }
            at += dst.len();
        }
        Ok(Cow::Owned(result))
    }
    pub(super) fn floats(&self, c: &Checkpoint) -> Result<Vec<f32>> {
        let n = count(&self.shape[1..])?;
        let raw = self.read(c, 0, n)?;
        Rows::new(&raw, self.shape[0], n, self.encoding)?.floats()
    }
}

fn nibble(data: &[u8], i: usize) -> u8 {
    data[i / 2] >> (4 * (i % 2)) & 15
}
fn half_at(buf: &[u8], i: usize) -> [u8; 2] {
    [buf[2 * i], buf[2 * i + 1]]
}
fn fractional(codes: &[u8], scale: [u8; 2], offset: [u8; 2], out: &mut [u8]) -> Result<()> {
    // Every Q4_K sub-block shares the same multiplier. Select the
    // 6-bit minimum whose half-precision product is nearest -s*o.
    let min = -f16::from_le_bytes(scale).to_f64() * f16::from_le_bytes(offset).to_f64();
    let mut best = (f64::INFINITY, 0u8, f16::ZERO);
    for i in 1..64u8 {
        let half = f16::from_f64(min / f64::from(i));
        let error = (half.to_f64() * f64::from(i) - min).abs();
        if error < best.0 {
            best = (error, i, half);
        }
    }
    let (error, m, dmin) = best;
    ensure!(error.is_finite(), "invalid fractional Q4 offset");
    out[..2].copy_from_slice(&scale);
    out[2..4].copy_from_slice(&dmin.to_le_bytes());
    out[4..8].fill(1);
    out[8..12].fill(m | ((m >> 4) << 6));
    out[12..16].fill(1 | ((m & 15) << 4));
    for (i, b) in out[16..].iter_mut().enumerate() {
        let low = i / 32 * 64 + i % 32;
        *b = nibble(codes, low) | (nibble(codes, low + 32) << 4);
    }
    Ok(())
}

impl Unit {
    fn pack(
        &self,
        c: &Checkpoint,
        codes: &Entry,
        groups: usize,
        first: usize,
        out: &mut [u8],
        f: super::super::Format,
    ) -> Result<()> {
        let data = codes.bytes(c);
        let start = first * groups;
        let bytes = f.bytes;
        let block = f.block;
        let payload = |i: usize, n: usize| &data[i * n..(i + 1) * n];
        match self {
            Self::Affine { scale, bias } => {
                let scales = scale.bytes(c);
                let biases = bias.bytes(c);
                let factor = |v: [u8; 2]| {
                    if scale.dtype == Dtype::BF16 {
                        v
                    } else {
                        bf16::from_f32(f16::from_le_bytes(v).to_f32()).to_le_bytes()
                    }
                };
                for (i, dst) in out.chunks_exact_mut(bytes).enumerate() {
                    let j = start + i;
                    dst[..2].copy_from_slice(&factor(half_at(scales, j)));
                    dst[2..4].copy_from_slice(&factor(half_at(biases, j)));
                    dst[4..].copy_from_slice(payload(j, bytes - 4));
                }
            }
            Self::Mx(scale) => {
                let scales = scale.bytes(c);
                for (i, dst) in out.chunks_exact_mut(bytes).enumerate() {
                    let j = start + i;
                    dst[0] = scales[j];
                    let raw = payload(j, bytes - 1);
                    if bytes == 33 {
                        ensure!(scales[j] <= 246, "invalid MXFP8 exponent");
                        dst[1..].copy_from_slice(raw);
                    } else {
                        for (x, v) in dst[1..].iter_mut().enumerate() {
                            *v = nibble(raw, x) | (nibble(raw, x + 16) << 4);
                        }
                    }
                }
            }
            Self::Fp8 {
                scales,
                every,
                blocks,
            } => {
                for (i, dst) in out.chunks_exact_mut(bytes).enumerate() {
                    let j = start + i;
                    let scale = scales[(j / groups / every) * blocks + j % groups % blocks];
                    ensure!((256. * scale).is_finite(), "invalid FP8 scale");
                    dst[..4].copy_from_slice(&scale.to_le_bytes());
                    dst[4..].copy_from_slice(payload(j, block));
                }
            }
            Self::Nv {
                scale,
                global,
                every,
            } => {
                let scales = scale.bytes(c);
                let n = block / 16;
                for (i, dst) in out.chunks_exact_mut(bytes).enumerate() {
                    let j = start + i;
                    dst[..n].copy_from_slice(&scales[j * n..(j + 1) * n]);
                    dst[n..n + 4].copy_from_slice(&global[j / groups / every].to_le_bytes());
                    dst[n + 4..].copy_from_slice(payload(j, block / 2));
                }
            }
            Self::Fractional { scale, offset } => {
                let scales = scale.bytes(c);
                let offsets = offset.bytes(c);
                for (i, dst) in out.chunks_exact_mut(bytes).enumerate() {
                    let j = start + i;
                    fractional(
                        payload(j, 128),
                        half_at(scales, j),
                        half_at(offsets, j),
                        dst,
                    )?;
                }
            }
        }
        Ok(())
    }
}

/// Widen the few small projections that dispatch through the floating
/// kernels, without changing the storage of the large packed matrices.
pub(super) fn unpack(id: u32, bytes: &[u8]) -> Result<Vec<f32>> {
    let f = FORMATS[id as usize];
    let mut values = Vec::with_capacity(bytes.len() / f.bytes * f.block);
    for row in bytes.chunks_exact(f.bytes) {
        let word = || u32::from_le_bytes(row[..4].try_into().unwrap());
        if f.name.starts_with("af") || f.name.starts_with("zp") {
            let bits = (f.bytes - 4) * 8 / f.block;
            let mask = (1u32 << bits) - 1;
            let (step, bias) = if f.name.starts_with("af") {
                (
                    bf16::from_le_bytes(half_at(row, 0)).to_f32(),
                    bf16::from_le_bytes(half_at(row, 1)).to_f32(),
                )
            } else {
                let step = f32::from_bits(word() & !0x1ff);
                (step, -step * (word() & 0x1ff) as f32)
            };
            let mut packed = 0u32;
            let mut left = 0;
            for &v in &row[4..] {
                packed |= (v as u32) << left;
                left += 8;
                while left >= bits {
                    values.push((packed & mask) as f32 * step + bias);
                    packed >>= bits;
                    left -= bits;
                }
            }
        } else if matches!(f.name, "fp8" | "fp8128") {
            let scale = f32::from_bits(word());
            values.extend(row[4..].iter().map(|&v| e4m3(v) * scale));
        } else if f.name == "mxfp8" {
            let scale = 2f32.powi(row[0] as i32 - 127);
            values.extend(row[1..].iter().map(|&v| e4m3(v) * scale));
        } else if f.name.starts_with("nvfp4") {
            let n = f.block / 16;
            let scale = f32::from_le_bytes(row[n..n + 4].try_into().unwrap());
            for i in 0..f.block {
                let code = nibble(&row[n + 4..], i);
                let v = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(code & 7) as usize];
                values.push(if code >= 8 { -v } else { v } * scale * e4m3(row[i / 16]));
            }
        } else {
            bail!("cannot widen {}", f.name);
        }
    }
    require_finite(values)
}

impl<'a> Rows<'a> {
    pub(crate) fn trellis_planes(self) -> Result<Vec<super::trellis::Planes<'a>>> {
        let (file, source, first) = self.stored.context("missing trellis projection")?;
        let mut result = vec![];
        for (part, start, n) in source.window(first, self.rows)? {
            let Plane::Trellis(t) = &*part.data else {
                bail!("missing trellis planes")
            };
            result.extend(t.project(file, start, n)?);
        }
        Ok(result)
    }
}
