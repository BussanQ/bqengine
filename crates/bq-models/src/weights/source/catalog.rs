// SPDX-License-Identifier: Apache-2.0
// Checkpoint aliases and normalization follow Splash 1.9.3 SafetensorsImage.
//! Translate checkpoint module names once at load time. The target plan
//! then validates the same logical shapes for all physical weight formats.
use super::{Checkpoint, Material, PleHash};
use crate::descriptor::Layout;
use anyhow::{ensure, Context, Result};
use bq_core::Family;
use safetensors::Dtype;

mod inkling;
mod mistral;

struct Bind<'a> {
    file: &'a mut Checkpoint,
    layout: Layout,
    dst: String,
    src: String,
}
impl Checkpoint {
    fn put(&mut self, name: &str, m: Material) -> Result<()> {
        ensure!(
            self.catalog.insert(name.to_string(), m).is_none(),
            "duplicate weight alias {name}"
        );
        Ok(())
    }
    pub(super) fn translate(&mut self, s: Layout) -> Result<()> {
        if s.family == Family::Inkling {
            return self.inkling(s);
        }
        let model = ["language_model.model.", "model.language_model.", "model."]
            .into_iter()
            .find(|p| self.holds(&format!("{p}embed_tokens")))
            .context("missing token table")?;
        let head = if self.holds("language_model.lm_head") {
            ensure!(!self.holds("lm_head"), "two language heads");
            "language_model.lm_head"
        } else {
            "lm_head"
        };
        self.put(
            "token_embd.weight",
            self.matrix(&format!("{model}embed_tokens"), s.hidden)?,
        )?;
        self.put("output.weight", self.matrix(head, s.hidden)?)?;
        let centered = if s.family.is_qwen() || s.family == Family::Flint {
            self.centered(s, model)?
        } else {
            false
        };
        let mut b = Bind {
            file: self,
            layout: s,
            dst: String::new(),
            src: model.into(),
        };
        if s.hyper() {
            b.hyper("output_hc", "hyper_connection_mixer", centered, false)?;
            b.ple()?;
        } else {
            b.vector("output_norm.weight", "norm.weight", s.hidden, centered)?;
        }
        if s.family == Family::Nemo {
            b.factor(
                "hc_head_read.weight",
                "wide_residual_readout.read_logit",
                0.,
                1.,
                false,
            )?;
        }
        for i in 0..s.weight_layers() {
            b.dst = format!("blk.{i}.");
            b.src = format!("{model}layers.{i}.");
            match s.family {
                Family::Muse => b.muse(),
                Family::Nemo => b.nemo(i),
                _ => b.hybrid(i, centered),
            }
            .with_context(|| format!("reading layer {i}"))?;
        }
        Ok(())
    }
    // Some HF checkpoints store additive RMSNorm weights. Infer the
    // convention once from all Q/K norms. A gated GDN norm is never shifted.
    fn centered(&self, s: Layout, prefix: &str) -> Result<bool> {
        let expected = match s.family {
            Family::FlashNext => 1.454,
            Family::Flint => 1.707,
            Family::Qwen38 => 1.491,
            Family::Qwen35Moe => 1.414,
            _ => 1.490,
        };
        let mut sum = 0f64;
        let mut count = 0;
        for i in 0..s.layers {
            if s.gdn_heads() != 0 && i % 4 != 3 {
                continue;
            }
            for k in ["q", "k"] {
                let name = format!("{prefix}layers.{i}.self_attn.{k}_norm.weight");
                let values = self.entry(&name)?.floats(self)?;
                ensure!(
                    values.len() == s.dim,
                    "invalid attention norm width at {name}"
                );
                sum += values.iter().map(|&v| v as f64).sum::<f64>();
                count += values.len();
            }
        }
        Ok(sum / (count as f64) < expected - 0.5)
    }
}

impl Bind<'_> {
    fn key(&self, k: &str) -> String {
        format!("{}{k}", self.src)
    }
    fn has(&self, k: &str) -> bool {
        self.file.holds(&self.key(k))
    }
    fn put(&mut self, k: &str, value: Material) -> Result<()> {
        self.file.put(&format!("{}{k}", self.dst), value)
    }
    fn projection(&mut self, dst: &str, src: &str, cols: usize) -> Result<()> {
        self.put(dst, self.file.matrix(&self.key(src), cols)?)
    }
    fn matrix(&self, src: &str, cols: usize) -> Result<Material> {
        self.file.matrix(&self.key(src), cols)
    }
    fn raw(&mut self, dst: &str, src: &str, shape: &[usize]) -> Result<()> {
        let entry = self.file.entry(&self.key(src))?;
        self.put(dst, Material::plain(entry, shape.to_vec())?)
    }
    fn values(&mut self, dst: &str, data: Vec<f32>) -> Result<()> {
        self.put(dst, Material::values(vec![data.len()], data)?)
    }
    fn get(&self, src: &str) -> Result<Vec<f32>> {
        self.file.entry(&self.key(src))?.floats(self.file)
    }
    fn vector(&mut self, dst: &str, src: &str, n: usize, centered: bool) -> Result<()> {
        if !centered {
            return self.raw(dst, src, &[n]);
        }
        let mut v = self.get(src)?;
        ensure!(v.len() == n, "invalid normalization shape for {src}");
        for x in &mut v {
            *x += 1.;
        }
        self.values(dst, v)
    }
    fn decay(&mut self, dst: &str, src: &str) -> Result<()> {
        let x = self.get(src)?.into_iter().map(|a| -a.exp()).collect();
        self.values(dst, x)
    }
    fn hyper(&mut self, dst: &str, src: &str, centered: bool, inject: bool) -> Result<()> {
        let h = self.layout.hidden;
        let rank = h / 8;
        let width = 4 * h;
        self.vector(
            &format!("{dst}_norm.weight"),
            &format!("{src}.hc_norm.weight"),
            width,
            centered,
        )?;
        let down = self.matrix(&format!("{src}.input_mix_weight_down"), width)?;
        if inject {
            let extra = if down.shape[1] == rank + 4 {
                down.slice(rank, 4)?
            } else {
                self.matrix(&format!("{src}.block_inject_weight"), width)?
            };
            self.values(&format!("{dst}_inject.weight"), extra.floats(self.file)?)?;
        }
        ensure!(
            down.shape[1] == rank || inject && down.shape[1] == rank + 4,
            "invalid hyper-connection rank"
        );
        self.put(&format!("{dst}_down.weight"), down.slice(0, rank)?)?;
        self.projection(
            &format!("{dst}_up.weight"),
            &format!("{src}.input_mix_weight_up"),
            rank,
        )
    }

    fn hybrid(&mut self, i: usize, centered: bool) -> Result<()> {
        let s = self.layout;
        let h = s.hidden;
        if s.hyper() {
            self.hyper("hc_attn", "attn_hyper_connection", centered, true)?;
            self.hyper("hc_ffn", "mlp_hyper_connection", centered, true)?;
        } else {
            self.vector("attn_norm.weight", "input_layernorm.weight", h, centered)?;
            let dst = if s.family == Family::Flint {
                "ffn_norm.weight"
            } else {
                "post_attention_norm.weight"
            };
            self.vector(dst, "post_attention_layernorm.weight", h, centered)?;
        }
        if s.gdn_heads() != 0 && i % 4 != 3 {
            for (dst, src) in [
                ("attn_qkv.weight", "qkv"),
                ("attn_gate.weight", "z"),
                ("ssm_alpha.weight", "a"),
                ("ssm_beta.weight", "b"),
            ] {
                self.projection(dst, &format!("linear_attn.in_proj_{src}"), h)?;
            }
            let v = s.gdn_heads() * 128;
            self.raw(
                "ssm_conv1d.weight",
                "linear_attn.conv1d.weight",
                &[4, 4096 + v],
            )?;
            self.decay("ssm_a", "linear_attn.A_log")?;
            self.raw("ssm_dt.bias", "linear_attn.dt_bias", &[s.gdn_heads()])?;
            self.vector("ssm_norm.weight", "linear_attn.norm.weight", 128, false)?;
            self.projection("ssm_out.weight", "linear_attn.out_proj", v)?;
        } else {
            for key in ["q", "k", "v"] {
                self.projection(
                    &format!("attn_{key}.weight"),
                    &format!("self_attn.{key}_proj"),
                    h,
                )?;
            }
            for key in ["q", "k"] {
                self.vector(
                    &format!("attn_{key}_norm.weight"),
                    &format!("self_attn.{key}_norm.weight"),
                    s.dim,
                    centered,
                )?;
            }
            self.projection("attn_output.weight", "self_attn.o_proj", s.query * s.dim)?;
            if s.family == Family::Flint {
                self.vector(
                    "attn_sinks.weight",
                    "self_attn.softmax_offset",
                    s.query,
                    false,
                )?;
            }
            if s.hyper() {
                let qk = self.matrix("self_attn.indexer.index_qk_proj", h)?;
                ensure!(qk.shape == [h, 640], "invalid QSA projection");
                for (key, start, len) in [("q", 0, 512), ("k", 512, 128)] {
                    self.put(&format!("indexer.{key}_proj.weight"), qk.slice(start, len)?)?;
                    self.vector(
                        &format!("indexer.{key}_norm.weight"),
                        &format!("self_attn.indexer.{key}_layernorm.weight"),
                        128,
                        centered,
                    )?;
                }
            }
        }
        if s.experts == 0 || s.family == Family::Flint && !self.has("mlp.gate") {
            self.ffn(if s.family == Family::Flint {
                6144
            } else {
                s.inner
            })?;
        } else {
            self.projection("ffn_gate_inp.weight", "mlp.gate", h)?;
            self.experts()?;
            for proj in ["up", "gate", "down"] {
                let cols = if proj == "down" {
                    s.inner * if s.family == Family::Flint { 2 } else { 1 }
                } else {
                    h
                };
                let key = format!("ffn_{proj}_shexp.weight");
                let pair = "mlp.shared_expert.gate_up_proj";
                if proj != "down" && self.has(pair) {
                    let both = self.matrix(pair, h)?;
                    ensure!(
                        both.shape == [cols, 2 * s.inner],
                        "invalid shared gate and up tensor"
                    );
                    self.put(
                        &key,
                        both.slice(usize::from(proj == "up") * s.inner, s.inner)?,
                    )?;
                } else {
                    self.projection(&key, &format!("mlp.shared_expert.{proj}_proj"), cols)?;
                }
            }
            if s.family != Family::Flint {
                let projection = self.matrix("mlp.shared_expert_gate", h)?;
                self.values("ffn_gate_inp_shexp.weight", projection.floats(self.file)?)?;
            }
        }
        if s.hyper() && i == 1 {
            for key in ["key", "value"] {
                self.projection(&format!("ple_{key}.weight"), &format!("ple.{key}_proj"), h)?;
            }
            for key in ["key", "query", "conv"] {
                self.vector(
                    &format!("ple_norm_{key}.weight"),
                    &format!("ple.norm_{key}.weight"),
                    4 * h,
                    centered,
                )?;
            }
            self.raw("ple_conv1d.weight", "ple.conv1d.weight", &[4, h * 4])?;
        }
        Ok(())
    }

    fn ffn(&mut self, width: usize) -> Result<()> {
        for key in ["gate", "up", "down"] {
            self.projection(
                &format!("ffn_{key}.weight"),
                &format!("mlp.{key}_proj"),
                if key == "down" {
                    width
                } else {
                    self.layout.hidden
                },
            )?;
        }
        Ok(())
    }
    fn experts(&mut self) -> Result<()> {
        let Layout {
            experts: e,
            hidden: h,
            inner: w,
            ..
        } = self.layout;
        let fused = ["mlp.switch_mlp.gate_up_proj", "mlp.experts.gate_up_proj"]
            .into_iter()
            .find(|k| self.has(k));
        for key in ["gate", "up", "down"] {
            let (cols, rows) = if key == "down" { (w, h) } else { (h, w) };
            let stacked = format!("mlp.switch_mlp.{key}_proj");
            let direct = format!("mlp.experts.{key}_proj");
            let dst = format!("ffn_{key}_exps.weight");
            if self.has(&stacked) {
                self.projection(&dst, &stacked, cols)?;
            } else if self.has(&direct) {
                self.projection(&dst, &direct, cols)?;
            } else if let Some(pair) = fused.filter(|_| key != "down") {
                if key == "gate" {
                    self.projection("ffn_gate_up_exps.weight", pair, h)?;
                }
            } else {
                let parts = (0..e)
                    .map(|i| self.matrix(&format!("mlp.experts.{i}.{key}_proj"), cols))
                    .collect::<Result<_>>()?;
                self.put(&dst, Material::join(parts, vec![cols, rows, e])?)?;
            }
        }
        Ok(())
    }

    fn ple(&mut self) -> Result<()> {
        let prefix = self.key("layers.1.ple.ple_embedding.");
        let stem = format!("{prefix}ngram_embedding.");
        let path = ["shards.", "shard_", ""]
            .into_iter()
            .map(|s| format!("{stem}{s}"))
            .find(|p| self.file.holds(&format!("{p}0")))
            .context("missing PLE table")?;
        let cols = self.layout.hidden / 16;
        let mut shards = Vec::new();
        let mut sizes = Vec::new();
        let mut offsets = Vec::new();
        let mut total = 0usize;
        while self.file.holds(&format!("{path}{}", shards.len())) {
            let m = self.file.matrix(&format!("{path}{}", shards.len()), cols)?;
            offsets.push(total as u64);
            sizes.push(m.shape[1] as u64);
            total = total
                .checked_add(m.shape[1])
                .context("PLE table too large")?;
            shards.push(m);
        }
        let data = Material::join(shards, vec![cols, total])?;
        self.put("per_layer_token_embd.weight", data)?;
        let values = |name: &str, count: usize| -> Result<Vec<u64>> {
            let (ty, shape, bytes) = self.file.get(&format!("{prefix}{name}"))?;
            ensure!(
                ty == Dtype::I64 && shape == [count],
                "invalid PLE hash vector"
            );
            Ok(bytes
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(u64::from_le_bytes)
                .collect())
        };
        let multiply = if path == stem && !self.file.has(&format!("{prefix}layer_multipliers")) {
            ensure!(sizes.len() == 16, "expected one PLE table per head");
            multipliers(self.layout.vocab as u64)
        } else {
            let declared = values("ngram_heads_vocab_sizes", 16)?;
            ensure!(path != stem || sizes == declared, "PLE head sizes disagree");
            sizes = declared;
            offsets = values("ngram_heads_offsets", 16)?;
            values("layer_multipliers", 3)?
        };
        self.file.ple = Some(PleHash {
            sizes,
            offsets,
            multiply,
        });
        Ok(())
    }
}

// Recreate the model's seeded lookup indices when a per-head checkpoint
// omits the three fixed multipliers.
fn multipliers(vocab: u64) -> Vec<u64> {
    const STEP: u64 = 0x9E3779B97F4A7C15;
    let half = i64::MAX as u64 / vocab / 2;
    (2..5)
        .map(|n| {
            let x = 1234u64.wrapping_add(STEP.wrapping_mul(n));
            let x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            let x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
            2 * ((x ^ (x >> 31)) % half) + 1
        })
        .collect()
}
