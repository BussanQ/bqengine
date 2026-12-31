// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 QwenTarget, Flint and PagedAttention.
//! Qwen3 hybrid blocks and Flint. Pure-attention layers use the same
//! paged kernels for local windows and for global GQA.
use super::{attention, gdn::Gdn, Epilogue, Linear, Work};
use crate::{
    abi::*,
    descriptor::Layout,
    gpu::{Buf, Compute, Gpu, Kernel},
    state::{Batch, Geometry, CHUNK, PAGE},
    weights::{Layer, Model},
};
use anyhow::{ensure, Result};
use bq_core::Family;

pub(crate) struct Hybrid {
    gdn: Option<Gdn>,
    attention: Paged,
    ffn: Option<Ffn>,
}
impl Hybrid {
    pub fn new(gpu: &Gpu, g: Geometry, lanes: usize) -> Result<Self> {
        let width = match g.model.family {
            Family::Qwen38 => g.model.inner,
            Family::Flint => 6144,
            _ => 0,
        };
        Ok(Self {
            gdn: (g.gdn > 0)
                .then(|| Gdn::new(super::Scratch::new(gpu, None), g))
                .transpose()?,
            attention: Paged::new(gpu, g.model, lanes)?,
            ffn: (width > 0).then(|| Ffn::new(gpu, width)).transpose()?,
        })
    }

    pub fn forward(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        m: &Model,
        b: &Batch<'_>,
        embeddings: Option<&Buf>,
    ) -> Result<()> {
        let n = b.n;
        let s = b.geom().model;
        let lin = &w.linear;
        if let Some(x) = embeddings {
            let h = s.hidden as u32;
            super::copy_rows(
                p,
                x,
                &w.hidden[0],
                RowCopyParams {
                    rows: n as u32,
                    width: h,
                    source_stride: h,
                    destination_stride: h,
                    ..Default::default()
                },
            )?;
        } else {
            Linear::embed(p, &m.head["embedding"], &b.ids, &w.hidden[0], n)?;
        }
        let (mut attn, mut recurrent) = (0, 0);
        for (i, l) in m.layers.iter().enumerate() {
            let (input, out) = (&w.hidden[i % 2], &w.hidden[(i + 1) % 2]);
            let full = l.get("attn_q.weight").is_some();
            let first = &l[if full { "attn_q.weight" } else { "qkv" }];
            let prepare = lin.table_input(first, n);
            lin.norm(p, n, input, &l["attn_norm.weight"], &w.norm, prepare, 1e-6)?;
            if full {
                let window = if Geometry::sliding_layer(s.family, i) {
                    512
                } else {
                    0
                };
                self.attention.run(
                    p,
                    w,
                    l,
                    b,
                    attn,
                    window,
                    window > 0 || s.family != Family::Flint,
                    prepare,
                    input,
                    &w.branch,
                )?;
                attn += 1;
            } else {
                self.gdn.as_ref().unwrap().run(
                    p,
                    lin,
                    l,
                    b,
                    recurrent,
                    &w.norm,
                    &w.branch,
                    prepare,
                    Some(input),
                )?;
                recurrent += 1;
            }
            let norm = &l[if s.family == Family::Flint {
                "ffn_norm.weight"
            } else {
                "post_attention_norm.weight"
            }];
            if l.get("ffn_gate.weight").is_some() {
                self.ffn
                    .as_ref()
                    .unwrap()
                    .run(p, w, l, n, norm, &w.branch, out)?;
            } else {
                let moe = w.moe.as_ref().unwrap();
                lin.norm(p, n, &w.branch, norm, &w.norm, false, 1e-6)?;
                moe.experts(
                    p,
                    lin,
                    l,
                    n,
                    &w.norm,
                    b.decode.then_some((&b.layout, b.lanes())),
                )?;
                moe.combine(p, n, Some(&w.branch), out)?;
            }
            w.capture(p, b, i, out)?;
        }
        lin.norm(
            p,
            n,
            &w.hidden[s.layers % 2],
            &m.head["output_norm.weight"],
            &w.final_rows,
            false,
            1e-6,
        )
    }
}
pub(super) struct Ffn {
    gate: Buf,
    inner: Buf,
}
impl Ffn {
    pub fn new(gpu: &Gpu, width: usize) -> Result<Self> {
        let size = CHUNK * width * 2;
        Ok(Self {
            gate: gpu.alloc(size)?,
            inner: gpu.alloc(size)?,
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        l: &Layer,
        n: usize,
        norm: &crate::weights::Weight,
        x: &Buf,
        out: &Buf,
    ) -> Result<()> {
        let linear = &w.linear;
        let gate = &l["ffn_gate.weight"];
        let table = linear.table_input(gate, n);
        linear.norm(p, n, x, norm, &w.norm, table, 1e-6)?;
        linear.one(p, n, &w.norm, gate, &self.gate, Epilogue::Plain, table)?;
        linear.one(
            p,
            n,
            &w.norm,
            &l["ffn_up.weight"],
            &self.inner,
            Epilogue::Gate(&self.gate),
            table,
        )?;
        linear.one(
            p,
            n,
            &self.inner,
            &l["ffn_down.weight"],
            out,
            Epilogue::Residual(x),
            false,
        )
    }
}

pub(super) struct Paged {
    pub packed: Buf,
    queries: Buf,
    pub hidden: Buf,
    partials: Buf,
    stats: Buf,
}

impl Paged {
    pub fn new(gpu: &Gpu, s: Layout, lanes: usize) -> Result<Self> {
        let q = s.query * s.dim;
        let keys = s.kv * s.dim;
        let slots = 512 * s.kv * 8 * (s.query / s.kv);
        Ok(Self {
            packed: gpu.alloc(CHUNK * (q + keys) * 4)?,
            queries: gpu.alloc((CHUNK + lanes * (PAGE - 1)) * q * 2)?,
            hidden: gpu.alloc(CHUNK * q * 2)?,
            partials: gpu.alloc(slots * s.dim * 4)?,
            stats: gpu.alloc(slots * 8)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        l: &Layer,
        b: &Batch<'_>,
        layer: usize,
        window: usize,
        rotate: bool,
        prepared: bool,
        residual: &Buf,
        y: &Buf,
    ) -> Result<()> {
        let g = b.geom();
        let s = g.model;
        let q = l["attn_q.weight"].rows;
        let k = s.kv * s.dim;
        w.linear.project(
            p,
            b.n,
            &w.norm,
            &[
                (&l["attn_q.weight"], 0),
                (&l["attn_k.weight"], q),
                (&l["attn_v.weight"], q + k),
            ],
            &self.packed,
            q + 2 * k,
            Epilogue::Plain,
            prepared,
        )?;
        let out = &l["attn_output.weight"];
        let table = w.linear.table_input(out, b.n);
        self.attend(p, w, l, b, layer, window, rotate, table)?;
        w.linear.one(
            p,
            b.n,
            &self.hidden,
            out,
            y,
            Epilogue::Residual(residual),
            table,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        l: &Layer,
        b: &Batch<'_>,
        layer: usize,
        window: usize,
        rotate: bool,
        table: bool,
    ) -> Result<()> {
        let g = b.geom();
        let s = g.model;
        let group = s.query / s.kv;
        let suffix = match s.family {
            Family::Qwen38 => "",
            Family::Qwen36Moe => "_kv2_g8",
            Family::Qwen35Moe => "_kv2_g16",
            Family::Flint => "_kv4_g8_d128",
            Family::Muse => "_kv2_g16_d128",
            _ => unreachable!(),
        };
        let eps = if s.family == Family::Muse { "_e5" } else { "" };
        let rot = if rotate { "" } else { "_nope" };
        let windowed = window != 0;
        let slot = (0..layer)
            .filter(|&i| Geometry::sliding_layer(s.family, i) == windowed)
            .count();
        let mut all = attention::rows(b, slot);
        let (format, tables) = if windowed {
            all.kv.offset = (slot * (g.window / g.sliding)) as u32;
            (g.window_format(), &b.sliding)
        } else {
            (g.kv, &b.pages)
        };
        let name = format!("attention_{format}_qkv{suffix}{rot}{eps}_f32");
        let mut inputs = vec![
            &self.packed,
            &l["attn_q_norm.weight"].data,
            &l["attn_k_norm.weight"].data,
        ];
        if rotate {
            inputs.extend([&w.rope.tc, &w.rope.ts]);
        }
        inputs.extend([&self.queries, &b.layout]);
        p.call(
            Kernel::from(name.as_str()).extra(&[tables]),
            (s.query + s.kv, b.bound, b.lanes()),
            s.dim,
            &inputs,
            &all,
        )?;
        let local = if window == 0 {
            String::new()
        } else {
            format!("_w{window}")
        };
        let sinks = if s.family == Family::Flint {
            "_sinks"
        } else {
            ""
        };
        let target = if table { "_table16" } else { "" };
        let split = format!("attention_{format}_split{suffix}{local}");
        let reduce = format!("attention_reduce{suffix}{local}{sinks}{target}");
        let parts = if group <= 8 { 1 } else { 2 };
        let mut first = 0;
        while first < b.lanes() {
            let mut params = SplashAttentionParams {
                first_sequence: first as u32,
                rows: all.rows,
                trees: all.trees,
                kv: all.kv,
                ..Default::default()
            };
            let mut list = SplashAttentionSplits::default();
            let (mut slots, mut tiles, mut most) = (0usize, 0usize, 1);
            for (j, lane) in b.seq.iter().enumerate().skip(first) {
                let count = lane.rows.div_ceil(8);
                let pages = (lane.pos + lane.rows).div_ceil(PAGE);
                let pages = if window > 0 {
                    pages.min(window.div_ceil(PAGE) + 1)
                } else {
                    pages
                };
                let per = (32 / count).max(1);
                let splits = if b.decode {
                    pages.min((4 * w.linear.cores / (b.lanes() * s.kv * parts * count)).max(1))
                } else if count == 1 {
                    pages.div_ceil(16).clamp(32, 128).min(pages)
                } else {
                    (pages / 32).clamp(per, (256 / count).clamp(per, 32))
                };
                let end = slots + count * splits;
                if end * parts > 512 || tiles + count > params.tile_sequence.len() {
                    break;
                }
                let d = j - first;
                params.sequence[d] = SplashAttentionSequence {
                    first_slot: (slots * s.kv) as u32,
                    first_tile: tiles as u32,
                    split_count: splits as u32,
                    ..all.sequence[j]
                };
                params.tile_sequence[tiles..tiles + count].fill(d as u8);
                params.sequences += 1;
                list.first_slot[d] = params.sequence[d].first_slot;
                list.split_count[d] = splits as u32;
                slots = end;
                tiles += count;
                most = most.max(splits);
            }
            ensure!(tiles > 0, "attention split list is full");
            let mut pos = 0;
            for k in 0..most {
                for i in 0..params.sequences as usize {
                    if k >= list.split_count[i] as usize {
                        continue;
                    }
                    let pieces = (params.sequence[i].row_bound as usize).div_ceil(8 / parts);
                    for j in 0..pieces {
                        list.sequence[pos] = i as u8;
                        list.part[pos] = j as u16;
                        list.index[pos] = k as u8;
                        pos += 1;
                    }
                }
            }
            list.threadgroups = [s.kv as u32, pos as u32, 1];
            p.call(
                Kernel::from(split.as_str()).inline(&list).extra(&[tables]),
                (s.kv, pos),
                256,
                &[
                    &self.queries,
                    &self.partials,
                    &self.stats,
                    &b.tree,
                    &b.layout,
                ],
                &params,
            )?;
            let mut bindings = vec![
                &self.partials,
                &self.stats,
                &self.packed,
                &self.hidden,
                &w.linear.table,
                &w.linear.sums,
                &b.layout,
            ];
            if !sinks.is_empty() {
                bindings.push(&l["attn_sinks.weight"]);
            }
            p.call(
                Kernel::from(reduce.as_str()).inline(&list),
                (s.kv, 8 * group, tiles),
                s.dim,
                &bindings,
                &params,
            )?;
            first += params.sequences as usize;
        }
        Ok(())
    }
}

/// Muse retains the residual stream in FP32. Its sublayers apply a
/// post-norm before accumulating, and the same kernel prepares the next
/// input norm. The final norm incorporates the checkpoint's logit scale.
pub(crate) struct Muse {
    attention: Paged,
    ffn: Ffn,
    stream: Buf,
    ones: Buf,
    final_norm: Buf,
}

impl Muse {
    pub fn new(gpu: &Gpu, s: Layout, lanes: usize, head: &Layer) -> Result<Self> {
        let mut values = vec![0f32; s.hidden];
        head["output_norm.weight"].read(&mut values);
        for x in &mut values {
            *x *= 0.19611613;
        }
        Ok(Self {
            attention: Paged::new(gpu, s, lanes)?,
            ffn: Ffn::new(gpu, s.inner)?,
            stream: gpu.alloc(CHUNK * s.hidden * 4)?,
            ones: gpu.upload(&vec![1f32; s.hidden])?,
            final_norm: gpu.upload(&values)?,
        })
    }
    pub fn forward(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        m: &Model,
        b: &Batch<'_>,
        embedding: Option<&Buf>,
    ) -> Result<()> {
        let h = w.hidden_size as u32;
        let n = b.n;
        let linear = &w.linear;
        if let Some(x) = embedding {
            p.call(
                "copy_rows_bf16_f32",
                (n * h as usize).div_ceil(256),
                256,
                &[x, &self.stream],
                &RowCopyParams {
                    rows: n as u32,
                    width: h,
                    source_stride: h,
                    destination_stride: h,
                    ..Default::default()
                },
            )?;
        } else {
            let emb = &m.head["embedding"];
            p.call(
                format!("gguf_embed_f32_{}", emb.suffix()).as_str(),
                (n * h as usize).div_ceil(256),
                256,
                &[&b.ids, emb, &self.stream],
                &GgufEmbedParams {
                    rows: n as u32,
                    vocabulary: emb.rows as u32,
                    hidden: h,
                },
            )?;
        }
        p.call(
            "norm_rms_f32_rows_e5_f32",
            n,
            256,
            &[&self.stream, &self.ones, &self.stream],
            &h,
        )?;
        p.call(
            "norm_rms_f32_input_e5_f32",
            n,
            256,
            &[&self.stream, &m.layers[0]["attn_norm.weight"], &w.norm],
            &h,
        )?;
        for (i, l) in m.layers.iter().enumerate() {
            let sliding = i % 4 != 3;
            linear.project(
                p,
                n,
                &w.norm,
                &[
                    (&l["attn_q.weight"], 0),
                    (&l["attn_k.weight"], 8192),
                    (&l["attn_v.weight"], 8448),
                ],
                &self.attention.packed,
                8704,
                Epilogue::Plain,
                false,
            )?;
            let table = linear.table_input(&l["attn_output.weight"], n);
            self.attention.attend(
                p,
                w,
                l,
                b,
                i,
                if sliding { 2047 } else { 0 },
                sliding,
                table,
            )?;
            linear.one(
                p,
                n,
                &self.attention.hidden,
                &l["attn_output.weight"],
                &w.branch,
                Epilogue::Plain,
                table,
            )?;
            p.call(
                "norm_rms_residual_e8_rms_e5_f32",
                n,
                256,
                &[
                    &w.branch,
                    &l["post_attention_norm.weight"],
                    &self.stream,
                    &l["ffn_norm.weight"],
                    &w.norm,
                ],
                &h,
            )?;
            linear.mul(p, n, &w.norm, &l["ffn_gate.weight"], &self.ffn.gate)?;
            linear.one(
                p,
                n,
                &w.norm,
                &l["ffn_up.weight"],
                &self.ffn.inner,
                Epilogue::Gate(&self.ffn.gate),
                linear.table_input(&l["ffn_gate.weight"], n),
            )?;
            linear.mul(p, n, &self.ffn.inner, &l["ffn_down.weight"], &w.branch)?;
            let (norm, y) = if let Some(next) = m.layers.get(i + 1) {
                (&next["attn_norm.weight"].data, &w.norm)
            } else {
                (&self.final_norm, &w.final_rows)
            };
            p.call(
                "norm_rms_residual_e8_rms_e5_f32",
                n,
                256,
                &[&w.branch, &l["post_ffw_norm.weight"], &self.stream, norm, y],
                &h,
            )?;
            w.capture_as(p, b, i, &self.stream, "copy_rows_f32_bf16")?;
        }
        Ok(())
    }
}
