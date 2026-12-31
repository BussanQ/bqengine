// SPDX-License-Identifier: Apache-2.0
// Weight conversion and plane geometry adapted from Splash 1.9.3.
use super::{Block, Encoding, Mode, Plan, Rows, Section, FORMATS};
use crate::{
    abi::GgufRepackParams,
    gpu::{Buf, Gpu},
};
use anyhow::{ensure, Context, Result};
use half::{bf16, f16};
use std::{
    collections::HashMap,
    ops::{Deref, Index},
};

pub(crate) struct Weight {
    pub signs: Option<Buf>,
    pub update: Option<Box<super::adapter::Update>>,
    pub cols: usize,
    pub rows: usize,
    pub mode: Mode,
    pub format: u32,
    pub data: Buf,
    pub second: Buf,
    pub meta: Buf,
}
impl Deref for Weight {
    type Target = Buf;
    fn deref(&self) -> &Buf {
        &self.data
    }
}
impl Weight {
    pub fn float(data: Buf, cols: usize, rows: usize) -> Self {
        Self {
            signs: None,
            update: None,
            rows,
            cols,
            mode: Mode::F32,
            format: u32::MAX,
            second: data.clone(),
            meta: data.clone(),
            data,
        }
    }
    pub fn planes(&self) -> [&Buf; 3] {
        [&self.data, &self.second, &self.meta]
    }
    pub fn suffix(&self) -> &'static str {
        FORMATS[self.format as usize].name
    }
    pub fn is_float(&self) -> bool {
        matches!(self.mode, Mode::Bf16 | Mode::F32)
    }
    pub fn slice(&self, first: usize, count: usize) -> Self {
        assert!(count > 0 && first + count <= self.rows);
        let f = FORMATS[self.format as usize];
        let groups = first * self.cols / 32;
        let plane = |b: &Buf, offset| if offset > 0 { b.at(offset) } else { b.clone() };
        Self {
            signs: self.signs.clone(),
            update: None,
            rows: count,
            data: plane(&self.data, groups * f.first),
            second: plane(&self.second, groups * f.second),
            meta: plane(&self.meta, groups / f.groups * f.meta),
            ..*self
        }
    }

    fn plain(data: Buf, s: &Section<'_>, format: u32) -> Self {
        Self {
            signs: None,
            update: None,
            rows: s.rows,
            cols: s.cols,
            mode: s.mode,
            format,
            second: data.clone(),
            meta: data.clone(),
            data,
        }
    }
}

pub(crate) struct Layer {
    pub bank: Option<super::experts::Bank>,
    pub(super) weights: HashMap<String, Weight>,
    pub bias: Option<Buf>,
    pub low_bias: bool,
    pub scales: Option<Buf>,
    pub addresses: Option<Buf>,
}

impl Layer {
    pub fn get(&self, key: &str) -> Option<&Weight> {
        self.weights.get(key)
    }
}
impl Index<&str> for Layer {
    type Output = Weight;
    fn index(&self, key: &str) -> &Weight {
        &self.weights[key]
    }
}
pub(crate) struct Model {
    pub head: Layer,
    pub layers: Vec<Layer>,
}

impl Plan<'_> {
    /// Collect the same format IDs passed to the repacker, including the
    /// draft's AF4 and optional conversion of half-precision weights to Q8.
    pub(crate) fn projection_formats(
        &self,
        quantize: bool,
        formats: &mut super::ProjectionFormats,
    ) -> Result<()> {
        for block in std::iter::once(&self.head).chain(&self.layers) {
            for section in block.0.values() {
                if matches!(section.mode, Mode::Draft | Mode::Planes) {
                    let (format, _) = section.packed_format(quantize)?;
                    formats[format as usize] = true;
                }
            }
        }
        Ok(())
    }

    pub fn upload(&self, gpu: &Gpu, quantize_f16: bool) -> Result<Model> {
        self.load(gpu, quantize_f16, None)
    }
    pub fn load(
        &self,
        gpu: &Gpu,
        quantize_f16: bool,
        stores: Option<super::experts::Stores>,
    ) -> Result<Model> {
        let mut banks = stores.into_iter().flat_map(|s| s.banks);
        let head = self.head.upload(gpu, quantize_f16, None)?;
        let mut layers = Vec::with_capacity(self.layers.len());
        for (i, b) in self.layers.iter().enumerate() {
            layers.push(
                b.upload(gpu, quantize_f16, banks.next().flatten())
                    .with_context(|| format!("loading layer {i}"))?,
            );
        }
        let mut model = Model { head, layers };
        if let Some(r) = &self.rotation {
            r.attach(gpu, &mut model)?;
        }
        Ok(model)
    }
}

impl Block<'_> {
    fn upload(
        &self,
        gpu: &Gpu,
        quantize_f16: bool,
        bank: Option<super::experts::Bank>,
    ) -> Result<Layer> {
        let mut weights = HashMap::with_capacity(self.0.len());
        // A fused gate call takes exactly one scalar type. Preserve all
        // FP32 mantissas unless every matrix in that call can be narrowed.
        let exact = |s: &Section<'_>| {
            s.parts.iter().all(|r| match r.encoding {
                Encoding::Bf16 => true,
                Encoding::F32 => r
                    .bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|b| b[0] == 0 && b[1] == 0),
                _ => false,
            })
        };
        let attention_gates = self
            .0
            .iter()
            .filter(|(k, _)| ["q_", "k_", "v_"].iter().any(|p| k.starts_with(p)))
            .all(|(_, s)| exact(s));
        let ffn_gate = self
            .0
            .iter()
            .filter(|(k, _)| matches!(k.as_str(), "ffn_down" | "ffn_forget" | "ffn_gain"))
            .all(|(_, s)| exact(s));
        for (name, section) in &self.0 {
            if let Some(bank) = &bank {
                if let Some(i) = super::experts::NAMES.iter().position(|k| *k == name) {
                    weights.insert(name.clone(), bank.weight(i));
                    continue;
                }
            }
            let narrow = match name.as_str() {
                "ffn_down" | "ffn_forget" | "ffn_gain" => ffn_gate,
                n if ["q_", "k_", "v_"].iter().any(|p| n.starts_with(p)) => attention_gates,
                "ffn_gate_inp.weight"
                | "attn_k_conv_proj.weight"
                | "attn_v_conv_proj.weight"
                | "attn_sink_proj.weight"
                | "beta_alpha" => exact(section),
                _ => false,
            };
            let converted;
            let section = if narrow && section.mode == Mode::F32 {
                converted = Section {
                    mode: Mode::Bf16,
                    parts: section.parts.clone(),
                    ..*section
                };
                &converted
            } else {
                section
            };
            let w = section
                .upload(gpu, quantize_f16)
                .with_context(|| format!("loading {name}"))?;
            weights.insert(name.clone(), w);
        }
        let mut low_bias = false;
        let bias = if let Some(b) = weights.get("attn_rel_bias.weight") {
            // High and residual BF16 rows in descending distance, 64 rows
            // of zero padding on each side for the pairs kernels.
            let mut table = vec![0u16; 2 * 1152 * 16];
            for d in 0..1024 {
                for n in 0..16 {
                    let value = b.get::<f32>(d * 16 + n);
                    ensure!(value.is_finite(), "non-finite relative attention bias");
                    let hi = bf16::from_f32(value);
                    let pos = (1087 - d) * 16 + n;
                    table[pos] = hi.to_bits();
                    low_bias |= value != hi.to_f32();
                    table[1152 * 16 + pos] = bf16::from_f32(value - hi.to_f32()).to_bits();
                }
            }
            Some(gpu.upload(&table)?)
        } else {
            None
        };
        let (scales, addresses) = if let Some(w) = weights.get("ffn_gate_inp.weight") {
            let n = w.rows;
            let mut scales = vec![1f32; n * 3];
            let mut addresses = Vec::with_capacity(9);
            for (i, name) in ["gate", "up", "down"].into_iter().enumerate() {
                let key = format!("ffn_{name}_exps.scale");
                if let Some(plane) = weights.get(&key).or_else(|| {
                    (i < 2)
                        .then(|| weights.get("ffn_gate_up_exps.scale"))
                        .flatten()
                }) {
                    plane.read(&mut scales[n * i..n * (i + 1)]);
                }
                addresses.extend(
                    weights
                        .get(name)
                        .unwrap_or(&weights["up"])
                        .planes()
                        .map(Buf::address),
                );
            }
            (Some(gpu.upload(&scales)?), Some(gpu.upload(&addresses)?))
        } else {
            (None, None)
        };
        Ok(Layer {
            bank,
            weights,
            bias,
            low_bias,
            scales,
            addresses,
        })
    }
}

pub(super) fn to_q8(t: Rows<'_>) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(t.bytes.len() / 64 * 34);
    for block in t.bytes.as_chunks::<64>().0 {
        let mut x = [0f32; 32];
        let mut peak = 0f32;
        for (v, bytes) in x.iter_mut().zip(block.as_chunks::<2>().0) {
            *v = if t.encoding == Encoding::Bf16 {
                bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
            } else {
                f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
            };
            ensure!(v.is_finite(), "non-finite input to Q8_0");
            peak = peak.max(v.abs());
        }
        let d = peak / 127.;
        let inverse = if d == 0. { 0. } else { 1. / d };
        let scale = f16::from_f32(d);
        ensure!(scale.is_finite(), "Q8_0 scale overflow");
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend(x.map(|v| (v * inverse).round() as i8 as u8));
    }
    Ok(out)
}

/// Turn interleaved llama.cpp blocks into native E4M3 scales, g and
/// consecutive nibble pairs. Expert-specific scales are applied by the MoE.
pub(crate) fn nvfp4(t: Rows<'_>, format: u32) -> Vec<u8> {
    let f = FORMATS[format as usize];
    let units = f.block / 64;
    let mut dst = vec![0; t.bytes.len() / (units * 36) * f.bytes];
    for (block, source) in dst
        .chunks_exact_mut(f.bytes)
        .zip(t.bytes.chunks_exact(36 * units))
    {
        block[4 * units..4 * units + 4].copy_from_slice(&1f32.to_le_bytes());
        for (q, raw) in source.as_chunks::<36>().0.iter().enumerate() {
            for i in 0..4 {
                block[4 * q + i] = if raw[i] == 127 { 0 } else { raw[i] & 127 };
                let base = f.meta + 32 * q + 8 * i;
                let pairs = &raw[4 + 8 * i..12 + 8 * i];
                for j in 0..4 {
                    let (a, b) = (pairs[2 * j], pairs[2 * j + 1]);
                    block[base + j] = (a & 15) | (b << 4);
                    block[base + j + 4] = (a >> 4) | (b & 0xf0);
                }
            }
        }
    }
    dst
}

impl Section<'_> {
    fn packed_format(&self, quantize: bool) -> Result<(u32, bool)> {
        let encoding = self.parts[0].encoding;
        if self.mode == Mode::Draft {
            return Ok((26, false));
        }
        if self.mode == Mode::Planes
            && quantize
            && matches!(encoding, Encoding::F16 | Encoding::Bf16)
        {
            return Ok((6, true));
        }
        Ok((encoding.packed(self.cols)?, false))
    }

    /// A large contiguous GGUF matrix can feed the repacker directly.
    /// Multi-part matrices, padded rows and quantization conversions
    /// still need an owned staging buffer.
    fn packed_input(
        &self,
        gpu: &Gpu,
        storage_rows: usize,
        stride: usize,
        format: u32,
        q8: bool,
    ) -> Result<Buf> {
        let len = storage_rows
            .checked_mul(stride)
            .context("packed input size overflow")?;
        let first = self.parts[0];
        if self.mode == Mode::Planes
            && !q8
            && first.encoding != Encoding::Nvfp4
            && self.parts.len() == 1
            && first.rows == storage_rows
            && first.bytes.len() == len
        {
            if let Some(buf) = first.mapped(gpu)? {
                return Ok(buf);
            }
        }
        let src = gpu.alloc(len)?;
        let mut offset = 0;
        for &part in &self.parts {
            // Repack discontiguous or quantized checkpoint planes in
            // bounded strips. Plain GGUF data remains a borrowed slice.
            let strip = if part.bytes.is_empty() || q8 || part.encoding == Encoding::Nvfp4 {
                ((4 << 20) / stride).max(1)
            } else {
                part.rows
            };
            for at in (0..part.rows).step_by(strip) {
                let window = part.range(at, (part.rows - at).min(strip));
                let raw = window.raw()?;
                if window.encoding == Encoding::Nvfp4 {
                    src.write_at(offset, &nvfp4(window, format));
                } else if q8 {
                    src.write_at(
                        offset,
                        &to_q8(Rows::new(&raw, self.cols, window.rows, window.encoding)?)?,
                    );
                } else {
                    ensure!(raw.len() == window.rows * stride, "weight stride mismatch");
                    src.stage(offset, &raw)?;
                }
                offset += window.rows * stride;
            }
        }
        Ok(src)
    }

    fn upload(&self, gpu: &Gpu, quantize: bool) -> Result<Weight> {
        let first = self.parts[0];
        let (rows, cols) = (self.rows, self.cols);
        if let Encoding::Trellis(code) = first.encoding {
            return super::trellis::upload(gpu, self, code);
        }
        if matches!(self.mode, Mode::F32 | Mode::Bf16) {
            let wide = self.mode == Mode::F32;
            let encoding = if wide { Encoding::F32 } else { Encoding::Bf16 };
            let buf = gpu.alloc(cols * rows * if wide { 4 } else { 2 })?;
            let mut at = 0;
            for part in &self.parts {
                if part.encoding == encoding {
                    buf.write_at(at, &part.raw()?);
                } else if wide {
                    buf.write_at(at, &part.floats()?);
                } else {
                    let values = part
                        .floats()?
                        .into_iter()
                        .map(|v| bf16::from_f32(v).to_bits())
                        .collect::<Vec<_>>();
                    buf.write_at(at, &values);
                }
                at += part.rows * part.cols * if wide { 4 } else { 2 };
            }
            return Ok(Weight::plain(buf, self, if wide { u32::MAX } else { 41 }));
        }
        let draft = self.mode == Mode::Draft;
        let (format, q8) = self.packed_format(quantize)?;
        let f = FORMATS[format as usize];
        let stride = if draft {
            2 * cols
        } else {
            cols / f.block * f.bytes
        };
        let storage_rows = if self.mode == Mode::Embedding {
            rows
        } else {
            rows.next_multiple_of(64)
        };
        let src = self.packed_input(gpu, storage_rows, stride, format, q8)?;
        if self.mode == Mode::Embedding {
            return Ok(Weight::plain(src, self, format));
        }

        let groups = storage_rows * (cols / 32);
        let p1 = groups * f.first;
        let meta = p1 + groups * f.second;
        let total = meta + groups / f.groups * f.meta;
        let dst = gpu.alloc(total)?;
        let params = GgufRepackParams {
            rows: storage_rows.try_into()?,
            input_size: cols.try_into()?,
            fmt: format,
            src_row_bytes: stride.try_into()?,
            dst_plane1: p1.try_into()?,
            dst_meta: meta.try_into()?,
        };
        if draft {
            let invalid = gpu.alloc(4)?;
            let args = [
                params.input_size,
                params.rows,
                format,
                params.src_row_bytes,
                params.dst_plane1,
                params.dst_meta,
            ];
            gpu.run(|p| {
                p.call(
                    "ink_affine_planes",
                    (groups / 2).div_ceil(256),
                    256,
                    &[&src, &dst, &invalid],
                    &args,
                )
            })?;
            ensure!(invalid.get::<u32>(0) == 0, "draft has non-finite values");
        } else {
            gpu.run(|p| {
                p.call(
                    "gguf_repack",
                    groups.div_ceil(256),
                    256,
                    &[&src, &dst],
                    &params,
                )
            })?;
        }
        Ok(Weight {
            signs: None,
            update: None,
            cols,
            rows: storage_rows,
            format,
            mode: self.mode,
            data: dst.view(0, p1),
            second: dst.at(p1),
            meta: dst.at(meta),
        })
    }
}

/// Only for command encoding tests. All weights alias one dummy allocation.
/// The generated command buffer is never submitted to the GPU.
#[cfg(test)]
pub(crate) fn shapes(plan: Plan<'_>, scratch: &Buf) -> Model {
    let layer = |block: Block<'_>| {
        let weights = block
            .0
            .into_iter()
            .map(|(name, s)| {
                let format = if matches!(s.mode, Mode::F32 | Mode::Bf16) {
                    41
                } else {
                    6
                };
                let mut w = Weight::plain(scratch.clone(), &s, format);
                if w.mode == Mode::Planes {
                    w.rows = w.rows.next_multiple_of(64);
                }
                (name, w)
            })
            .collect();
        Layer {
            bank: None,
            weights,
            bias: Some(scratch.clone()),
            low_bias: false,
            addresses: Some(scratch.clone()),
            scales: Some(scratch.clone()),
        }
    };
    Model {
        head: layer(plan.head),
        layers: plan.layers.into_iter().map(layer).collect(),
    }
}
