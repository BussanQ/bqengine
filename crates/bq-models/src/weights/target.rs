// SPDX-License-Identifier: Apache-2.0
// GGUF plans derived from Splash 1.9.3 QwenHybridSections and Inkling2LoopGguf.
use super::{Block, Encoding, Layout, Mode::*, Plan, Rows, Source};
use anyhow::{ensure, Context, Result};
use bq_core::Family;

struct Layer<'a> {
    source: &'a Source,
    layout: Layout,
    prefix: String,
    weights: Block<'a>,
}

impl<'a> Layer<'a> {
    fn new(source: &'a Source, layout: Layout, prefix: String) -> Self {
        Self {
            source,
            layout,
            prefix,
            weights: Block::default(),
        }
    }
    fn name(&self, key: &str) -> String {
        format!("{}{key}", self.prefix)
    }
    fn has(&self, key: &str) -> bool {
        self.source.has(&self.name(key))
    }
    fn read(&self, key: &str, shape: &[usize]) -> Result<Rows<'a>> {
        self.source.tensor(&self.name(key), shape)
    }
    fn vector(&mut self, key: &str, n: usize) -> Result<()> {
        #[cfg(test)]
        if matches!(self.source, Source::Shapes(_)) {
            return self.weights.add(key, F32, self.read(key, &[n])?);
        }
        let name = self.name(key);
        let t = self.source.tensor(&name, self.source.dims(&name)?)?;
        ensure!(t.cols * t.rows == n, "{name} must contain {n} values");
        self.weights.add(key, F32, t.flat(n)?)
    }
    fn projection(&mut self, key: &str, cols: usize, rows: usize) -> Result<()> {
        let t = self.read(key, &[cols, rows])?;
        let mode = if t.encoding == Encoding::F32 {
            F32
        } else {
            Planes
        };
        self.weights.add(key, mode, t)
    }
    fn float_projection(&mut self, key: &str, cols: usize, rows: usize) -> Result<()> {
        let t = self.read(key, &[cols, rows])?;
        let mode = match t.encoding {
            Encoding::Trellis(_) => Planes,
            Encoding::Bf16 => Bf16,
            _ => F32,
        };
        self.weights.add(key, mode, t)
    }

    fn hyper(&mut self, stem: &str, inject: bool) -> Result<()> {
        let h = self.layout.hidden;
        let rank = h / 8;
        let width = 4 * h;
        self.vector(&format!("{stem}_norm.weight"), width)?;
        let fused = format!("{stem}_down_inject.weight");
        let down = format!("{stem}_down.weight");
        let extra = format!("{stem}_inject.weight");
        if inject && self.has(&fused) {
            let rows = self.read(&fused, &[width, rank + 4])?;
            self.weights.add(&down, Planes, rows.range(0, rank))?;
            self.weights.add(&extra, F32, rows.range(rank, 4))?;
        } else {
            self.projection(&down, width, rank)?;
            if inject {
                self.vector(&extra, 4 * width)?;
            }
        }
        self.projection(&format!("{stem}_up.weight"), rank, width)
    }

    // GGUF puts all first values of the GDN key heads first. The verify and
    // block-scan kernels expect the values of one key head to be adjacent.
    fn grouped(&self, t: Rows<'a>, start: usize, unit: usize) -> Vec<Rows<'a>> {
        if !self.source.gguf() {
            return vec![t];
        }
        let heads = self.layout.gdn_heads();
        let mut parts = Vec::new();
        if start > 0 {
            parts.push(t.range(0, start));
        }
        let per_key = heads / 16;
        for i in 0..heads {
            let at = (i % per_key) * 16 + i / per_key;
            parts.push(t.range(start + at * unit, unit));
        }
        parts
    }

    fn gdn(&mut self) -> Result<()> {
        let h = self.layout.hidden;
        let heads = self.layout.gdn_heads();
        let values = 128 * heads;
        let qk = 2 * 16 * 128;
        let conv = qk + values;
        let (qkv, z) = if self.has("attn_qkv_gate.weight") {
            let tensor = self.read("attn_qkv_gate.weight", &[h, conv + values])?;
            (tensor.range(0, conv), tensor.range(conv, values))
        } else {
            (
                self.read("attn_qkv.weight", &[h, conv])?,
                self.read("attn_gate.weight", &[h, values])?,
            )
        };
        self.weights
            .gather("qkv", Planes, self.grouped(qkv, qk, 128))?;
        self.weights.gather("z", Planes, self.grouped(z, 0, 128))?;
        let (beta, alpha) = if self.has("ssm_beta_alpha.weight") {
            let tensor = self.read("ssm_beta_alpha.weight", &[h, 2 * heads])?;
            (tensor.range(0, heads), tensor.range(heads, heads))
        } else {
            (
                self.read("ssm_beta.weight", &[h, heads])?,
                self.read("ssm_alpha.weight", &[h, heads])?,
            )
        };
        let mut ba = self.grouped(beta, 0, 1);
        ba.extend(self.grouped(alpha, 0, 1));
        let mode = match (beta.encoding, alpha.encoding) {
            (Encoding::Bf16, Encoding::Bf16) => Bf16,
            (Encoding::Blocks(a), Encoding::Blocks(b)) if a == b => Planes,
            _ => F32,
        };
        self.weights.gather("beta_alpha", mode, ba)?;
        let taps = self.read("ssm_conv1d.weight", &[4, conv])?;
        self.weights
            .gather("conv", Bf16, self.grouped(taps, qk, 128))?;
        for (key, mode) in [("ssm_a", F32), ("ssm_dt.bias", Bf16)] {
            let vec = self.read(key, &[heads])?.flat(1)?;
            self.weights.gather(key, mode, self.grouped(vec, 0, 1))?;
        }
        self.vector("ssm_norm.weight", 128)?;
        self.projection("ssm_out.weight", values, h)
    }

    fn experts(&mut self) -> Result<()> {
        let Layout {
            experts: e,
            hidden: h,
            inner: w,
            family,
            ..
        } = self.layout;
        self.float_projection("ffn_gate_inp.weight", h, e)?;
        let h = if family == Family::Nemo { 768 } else { h };
        let fused = self.has("ffn_gate_up_exps.weight");
        if fused {
            let pair = self.read("ffn_gate_up_exps.weight", &[h, w * 2, e])?;
            for (i, key) in ["gate", "up"].into_iter().enumerate() {
                let parts = (0..e)
                    .map(|expert| pair.range((2 * expert + i) * w, w))
                    .collect();
                self.weights.gather(key, Planes, parts)?;
            }
        } else {
            for key in ["gate", "up"] {
                if family == Family::Nemo && key == "gate" {
                    continue;
                }
                let t = self.read(&format!("ffn_{key}_exps.weight"), &[h, w, e])?;
                self.weights.add(key, Planes, t)?;
            }
        }
        let down = self.read("ffn_down_exps.weight", &[w, h, e])?;
        self.weights.add("down", Planes, down)?;
        for key in ["gate", "up", "gate_up", "down"] {
            let scale = format!("ffn_{key}_exps.scale");
            if self.has(&scale) {
                self.vector(&scale, e)?;
            }
        }
        if matches!(family, Family::Inkling | Family::Nemo) {
            self.vector("exp_probs_b.bias", e)?;
        } else {
            let width = if family == Family::Flint { 2 * w } else { w };
            for key in ["gate", "up"] {
                self.projection(&format!("ffn_{key}_shexp.weight"), h, width)?;
            }
            self.projection("ffn_down_shexp.weight", width, h)?;
            if self.has("ffn_gate_inp_shexp.weight") || family.is_qwen() {
                self.vector("ffn_gate_inp_shexp.weight", h)?;
            }
        }
        Ok(())
    }

    fn nemo(mut self, i: usize) -> Result<Block<'a>> {
        let h = self.layout.hidden;
        let (attention, mix, ffn) = super::nemo_block(i);
        for stem in ["attn", "ffn"] {
            if stem == "ffn" && !ffn {
                continue;
            }
            self.vector(&format!("hc_{stem}_read.weight"), 3)?;
            self.vector(&format!("hc_{stem}_mix.weight"), 9)?;
            self.vector(&format!("hc_{stem}_write.weight"), 3)?;
            self.vector(&format!("{stem}_norm.weight"), h)?;
        }
        if attention {
            self.projection("attn_q.weight", h, 4096)?;
            self.projection("attn_k.weight", h, 256)?;
            self.projection("attn_v.weight", h, 256)?;
            self.projection("attn_output.weight", 4096, h)?;
            for (stem, width) in [("q", h), ("k", 128)] {
                for kind in ["weight", "bias"] {
                    let name = format!("indexer.{stem}_norm.{kind}");
                    self.weights.add(&name, Bf16, self.read(&name, &[width])?)?;
                }
            }
            self.float_projection("indexer.attn_q_b.weight", h, 512)?;
            self.float_projection("indexer.attn_k.weight", h, 128)?;
            let name = "indexer.proj.weight";
            self.weights.add(name, F32, self.read(name, &[h, 4])?)?;
        } else {
            // GGUF stores the three updates in separate runs of 24 heads.
            // The scan consumes all three updates for each head together.
            let gguf = self.source.gguf();
            let updates = |x: Rows<'a>, first: usize, width: usize| -> Vec<_> {
                if !gguf {
                    return vec![x.range(first, 72 * width)];
                }
                (0..72)
                    .map(|j| x.range(first + (j % 3 * 24 + j / 3) * width, width))
                    .collect()
            };
            self.projection("attn_q.weight", h, 3072)?;
            for (key, width) in [("attn_k.weight", 128), ("attn_v.weight", 64)] {
                let x = self.read(key, &[h, 72 * width])?;
                self.weights.gather(key, Planes, updates(x, 0, width))?;
            }
            self.projection("attn_gate.weight", h, 1536)?;
            let mut beta = updates(self.read("ssm_beta.weight", &[h, 72])?, 0, 1);
            beta.push(self.read("ssm_alpha.weight", &[h, 24])?);
            self.weights.gather("beta_alpha", F32, beta)?;
            let taps = self.read("ssm_conv1d.weight", &[4, 16896])?;
            let mut conv = vec![taps.range(0, 3072)];
            conv.extend(updates(taps, 3072, 128));
            conv.extend(updates(taps, 12288, 64));
            self.weights.gather("conv", Bf16, conv)?;
            self.vector("ssm_a.weight", 24)?;
            self.vector("ssm_dt.bias", 24)?;
            self.vector("ssm_norm.weight", 1536)?;
            self.projection("attn_output.weight", 1536, h)?;
        }
        if ffn {
            let (tail, width) = if mix { ("_shexp", 4096) } else { ("", 12288) };
            self.projection(&format!("ffn_up{tail}.weight"), h, width)?;
            self.projection(&format!("ffn_down{tail}.weight"), width, h)?;
        }
        if mix {
            self.vector("hc_moe_read.weight", 3)?;
            self.vector("ffn_pre_exp_norm.weight", h)?;
            self.projection("ffn_latent_down.weight", h, 768)?;
            self.projection("ffn_latent_up.weight", 768, h)?;
            self.vector("ffn_routed_norm.weight", 768)?;
            self.experts()?;
        }
        Ok(self.weights)
    }

    fn muse(mut self) -> Result<Block<'a>> {
        let h = self.layout.hidden;
        let d = self.layout.dim;
        let paired = |x: Rows<'a>| -> Vec<Rows<'a>> {
            if !self.source.gguf() {
                return vec![x];
            }
            (0..x.rows)
                .map(|i| {
                    let j = i % d;
                    x.range(i - j + 2 * (j % (d / 2)) + j / (d / 2), 1)
                })
                .collect()
        };
        let mut q = paired(self.read("attn_q.weight", &[h, 4096])?);
        q.push(self.read("attn_gate.weight", &[h, 4096])?);
        self.weights.gather("attn_q.weight", Planes, q)?;
        for (name, cols, rows, mode) in [
            ("attn_k.weight", h, 256, Planes),
            ("attn_q_norm.weight", 1, d, F32),
            ("attn_k_norm.weight", 1, d, F32),
        ] {
            let values = if cols == 1 {
                self.read(name, &[d])?.flat(1)?
            } else {
                self.read(name, &[cols, rows])?
            };
            self.weights.gather(name, mode, paired(values))?;
        }
        for name in [
            "attn_norm.weight",
            "post_attention_norm.weight",
            "ffn_norm.weight",
            "post_ffw_norm.weight",
        ] {
            self.vector(name, h)?;
        }
        self.projection("attn_v.weight", h, 256)?;
        self.projection("attn_output.weight", 4096, h)?;
        self.projection("ffn_gate.weight", h, self.layout.inner)?;
        self.projection("ffn_up.weight", h, self.layout.inner)?;
        self.projection("ffn_down.weight", self.layout.inner, h)?;
        Ok(self.weights)
    }
    fn qwen(mut self, i: usize) -> Result<Block<'a>> {
        let s = self.layout;
        let h = s.hidden;
        if s.hyper() {
            self.hyper("hc_attn", true)?;
            self.hyper("hc_ffn", true)?;
        } else {
            self.vector("attn_norm.weight", h)?;
            self.vector(
                if s.family == Family::Flint {
                    "ffn_norm.weight"
                } else {
                    "post_attention_norm.weight"
                },
                h,
            )?;
        }
        if s.gdn_heads() != 0 && i % 4 != 3 {
            self.gdn()?;
        } else {
            let attn = s.query * s.dim;
            self.projection(
                "attn_q.weight",
                h,
                if s.family == Family::Flint {
                    attn
                } else {
                    attn * 2
                },
            )?;
            for name in ["attn_k.weight", "attn_v.weight"] {
                self.projection(name, h, s.kv * s.dim)?;
            }
            self.projection("attn_output.weight", attn, h)?;
            for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                self.vector(name, s.dim)?;
            }
            if s.hyper() {
                for (key, n) in [("q", 512), ("k", 128)] {
                    self.float_projection(&format!("indexer.{key}_proj.weight"), h, n)?;
                    self.vector(&format!("indexer.{key}_norm.weight"), 128)?;
                }
            }
            if s.family == Family::Flint {
                self.vector("attn_sinks.weight", s.query)?;
            }
        }
        if s.experts == 0 || (s.family == Family::Flint && !self.has("ffn_gate_inp.weight")) {
            let width = if s.family == Family::Flint {
                *self
                    .source
                    .dims(&self.name("ffn_gate.weight"))?
                    .get(1)
                    .context("invalid FFN size")?
            } else {
                s.inner
            };
            self.projection("ffn_gate.weight", h, width)?;
            self.projection("ffn_up.weight", h, width)?;
            self.projection("ffn_down.weight", width, h)?;
        } else {
            self.experts()?;
        }
        if s.hyper() && i == 1 {
            self.projection("ple_key.weight", h, 4 * h)?;
            self.projection("ple_value.weight", h, h)?;
            for key in [
                "ple_norm_key.weight",
                "ple_norm_query.weight",
                "ple_norm_conv.weight",
            ] {
                self.vector(key, 4 * h)?;
            }
            self.vector("ple_conv1d.weight", 16 * h)?;
        }
        Ok(self.weights)
    }

    fn inkling(mut self, i: usize, expanded: bool) -> Result<Block<'a>> {
        let h = self.layout.hidden;
        let full = i % 6 == 5;
        if i > 0 {
            self.vector("attn_res_query.weight", if full { 3 * h } else { h })?;
        }
        if full {
            for name in [
                "attn_q_inp_norm.weight",
                "attn_k_inp_norm.weight",
                "attn_v_inp_norm.weight",
            ] {
                self.vector(name, h)?;
            }
            for name in ["attn_k_conv_proj.weight", "attn_v_conv_proj.weight"] {
                self.float_projection(name, h, 32)?;
            }
        } else {
            self.vector("attn_norm.weight", h)?;
        }
        for (key, rows) in [
            ("q", 3072),
            ("gate", 3072),
            ("rel", 384),
            ("k", 1024),
            ("v", 1024),
        ] {
            self.projection(&format!("attn_{key}.weight"), h, rows)?;
        }
        self.float_projection("attn_sink_proj.weight", h, 24)?;
        self.projection("attn_output.weight", 3072, h)?;
        for (key, values) in [
            ("attn_q_clip.weight", 3072),
            ("attn_rel_clip.weight", 384),
            ("attn_rel_bias.weight", 16 * 1024),
            ("attn_k_conv.weight", 4 * 1024),
            ("attn_v_conv.weight", 4 * 1024),
            ("attn_post_conv.weight", 4 * h),
            ("ffn_res_query.weight", h),
            ("ffn_norm.weight", h),
            ("ffn_post_conv.weight", 4 * h),
        ] {
            self.vector(key, values)?;
        }
        self.experts()?;
        if (6..18).contains(&i) {
            if expanded {
                let q = self.source.tensor("loop_res_query.weight", &[h, 24])?;
                let kv = self.source.tensor("loop_kv_res_query.weight", &[h, 24])?;
                let at = 2 * (i - 6);
                self.weights.gather(
                    "loop_msg_query.weight",
                    F32,
                    vec![q.range(at, 1), kv.range(at, 2), q.range(at + 1, 1)],
                )?;
            } else {
                self.vector("loop_msg_query.weight", 4 * h)?;
            }
            for (n, key) in ["q", "k", "v", "ffn"].into_iter().enumerate() {
                let stem = if expanded {
                    ["attn", "k", "v", "mlp"][n].into()
                } else {
                    format!("{key}_ctrl")
                };
                for (kind, cols, rows) in [("down", 2 * h, 64), ("forget", 64, h), ("gain", 64, h)]
                {
                    let t = self.read(&format!("loop_{stem}_{kind}.weight"), &[cols, rows])?;
                    self.weights.add(&format!("{key}_{kind}"), F32, t)?;
                }
            }
        }
        Ok(self.weights)
    }
}

pub(crate) fn target(src: &Source, s: Layout) -> Result<Plan<'_>> {
    let mut head = Layer::new(src, s, String::new());
    let h = s.hidden;
    let embedding = head.read("token_embd.weight", &[h, s.vocab])?;
    head.weights.add("embedding", Embedding, embedding)?;
    head.projection("output.weight", h, s.vocab)?;
    if s.hyper() {
        head.hyper("output_hc", false)?;
        let key = "per_layer_token_embd.weight";
        let dims = src.dims(key)?;
        ensure!(
            dims.len() == 2 && dims[0] == h / 16 && dims[1] <= u32::MAX as usize,
            "invalid PLE table shape"
        );
        let table = src.tensor(key, dims)?;
        table.encoding.packed(table.cols)?;
    } else {
        head.vector("output_norm.weight", h)?;
    }
    if s.family == Family::Nemo {
        head.vector("hc_head_read.weight", 3)?;
    }
    if s.family == Family::Inkling {
        head.vector("token_embd_norm.weight", h)?;
        head.vector("output_res_query.weight", h)?;
    }
    let expanded =
        matches!(src,Source::Gguf(m) if m.header().architecture.as_deref()==Some("inkling2"));
    let mut layers = Vec::with_capacity(s.weight_layers());
    for i in 0..s.weight_layers() {
        let layer = Layer::new(src, s, format!("blk.{i}."));
        layers.push(
            match s.family {
                Family::Inkling => layer.inkling(i, expanded),
                Family::Muse => layer.muse(),
                Family::Nemo => layer.nemo(i),
                _ => layer.qwen(i),
            }
            .with_context(|| format!("{} weight layer {i}", s.family.name()))?,
        );
    }
    let mut plan = Plan {
        head: head.weights,
        layers,
        rotation: None,
    };
    plan.rotation = super::prism::parse(src, s, &plan)?;
    Ok(plan)
}

#[cfg(target_os = "macos")]
pub(super) fn expert_block(src: &Source, s: Layout, i: usize) -> Result<Block<'_>> {
    let mut layer = Layer::new(src, s, format!("blk.{i}."));
    layer.experts()?;
    Ok(layer.weights)
}
