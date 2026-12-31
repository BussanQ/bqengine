// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 Inkling2LoopSafetensors.
use super::{Bind, Checkpoint, Layout, Material};
use anyhow::{ensure, Context, Result};

#[derive(Clone, Copy, PartialEq)]
enum Names {
    Release,
    OmLx,
    Vlm,
    Lm,
}
use Names::*;

fn transpose(v: &[f32], width: usize, reverse: bool) -> Result<Vec<f32>> {
    ensure!(
        width > 0 && v.len().is_multiple_of(width),
        "incomplete transposed rows"
    );
    let n = v.len() / width;
    let mut out = vec![0.; v.len()];
    for (i, row) in v.chunks_exact(width).enumerate() {
        for (j, &x) in row.iter().enumerate() {
            out[j * n + if reverse { n - i - 1 } else { i }] = x;
        }
    }
    Ok(out)
}
impl Checkpoint {
    pub(super) fn inkling(&mut self, s: Layout) -> Result<()> {
        let (names, model, table) = [
            (Release, "model.llm.", "embed"),
            (OmLx, "model.", "embed"),
            (Vlm, "model.language_model.", "embed_tokens"),
            (Lm, "language_model.model.", "embed_tokens"),
        ]
        .into_iter()
        .find(|(_, prefix, k)| self.holds(&format!("{prefix}{k}")))
        .context("missing Inkling token table")?;
        let head = match names {
            Release => "model.llm.unembed",
            Lm => "language_model.lm_head",
            _ => "lm_head",
        };
        let h = s.hidden;
        self.put(
            "token_embd.weight",
            self.matrix(&format!("{model}{table}"), h)?,
        )?;
        self.put("output.weight", self.matrix(head, h)?)?;
        let mut b = Bind {
            file: self,
            layout: s,
            dst: String::new(),
            src: model.to_owned(),
        };
        b.raw("token_embd_norm.weight", "embed_norm.weight", &[h])?;
        b.raw(
            "output_res_query.weight",
            if names == Release {
                "attn_res.output_query"
            } else {
                "final_input.query"
            },
            &[h],
        )?;
        b.raw("output_norm.weight", "norm.weight", &[h])?;
        for i in 0..s.weight_layers() {
            b.dst = format!("blk.{i}.");
            b.src = format!("{model}layers.{i}.");
            b.ink_layer(names, model, i)
                .with_context(|| format!("Inkling layer {i}"))?;
        }
        Ok(())
    }
}

impl Bind<'_> {
    fn ink_layer(&mut self, names: Names, model: &str, i: usize) -> Result<()> {
        let h = self.layout.hidden;
        let full = i % 6 == 5;
        let alias = |keys: [&'static str; 4]| keys[names as usize];
        let layer_query = |release: String, other: &str| {
            if names == Release {
                format!("{model}{release}")
            } else {
                format!("{model}layers.{i}.{other}")
            }
        };
        if i > 0 {
            let k = if names == OmLx {
                "attn_input.query"
            } else {
                "attention_input.query"
            };
            let entry = self
                .file
                .entry(&layer_query(format!("attn_res.attn_queries.{}", i - 1), k))?;
            self.put(
                "attn_res_query.weight",
                Material::plain(entry, vec![if full { 3 * h } else { h }])?,
            )?;
        }
        let item = self.file.entry(&layer_query(
            format!("attn_res.mlp_queries.{i}"),
            "mlp_input.query",
        ))?;
        self.put("ffn_res_query.weight", Material::plain(item, vec![h])?)?;
        let local = matches!(names, Release | OmLx);
        if full {
            for key in ["q", "k", "v"] {
                let tail = if local { "norm" } else { "layernorm" };
                self.raw(
                    &format!("attn_{key}_inp_norm.weight"),
                    &format!("{key}_input_{tail}.weight"),
                    &[h],
                )?;
            }
        } else {
            self.raw(
                "attn_norm.weight",
                if local {
                    "attn_norm.weight"
                } else {
                    "input_layernorm.weight"
                },
                &[h],
            )?;
        }
        if names == OmLx {
            if full {
                let q = self.matrix("attn.q_proj", h)?;
                for (name, start, len) in [
                    ("q", 0, 3072),
                    ("rel", 3072, 384),
                    ("gate", 3456, 3072),
                    ("sink_proj", 6528, 24),
                ] {
                    self.put(&format!("attn_{name}.weight"), q.slice(start, len)?)?;
                }
                for name in ["k", "v"] {
                    let kv = self.matrix(&format!("attn.{name}_proj"), h)?;
                    self.put(&format!("attn_{name}.weight"), kv.slice(0, 1024)?)?;
                    self.put(
                        &format!("attn_{name}_conv_proj.weight"),
                        kv.slice(1024, 32)?,
                    )?;
                }
            } else {
                let q = self.matrix("attn.in_proj", h)?;
                for (name, start, len) in [
                    ("q", 0, 3072),
                    ("k", 3072, 1024),
                    ("v", 4096, 1024),
                    ("rel", 5120, 384),
                    ("gate", 5504, 3072),
                    ("sink_proj", 8576, 24),
                ] {
                    self.put(&format!("attn_{name}.weight"), q.slice(start, len)?)?;
                }
            }
        } else {
            for (name, release, other) in [
                ("q", "wq_du", "q_proj"),
                ("k", "wk_dv", "k_proj"),
                ("v", "wv_dv", "v_proj"),
                ("gate", "gate_attn", "gate_proj"),
                ("rel", "wr_du", "r_proj"),
                ("sink_proj", "attn_sink_proj", "sink_proj"),
                ("k_conv_proj", "k_sconv.weight_proj", "k_sconv.weight_proj"),
                ("v_conv_proj", "v_sconv.weight_proj", "v_sconv.weight_proj"),
            ] {
                if !full && name.ends_with("conv_proj") {
                    continue;
                }
                let src = if names == Release {
                    format!("attn.{release}")
                } else {
                    format!("self_attn.{other}")
                };
                self.projection(&format!("attn_{name}.weight"), &src, h)?;
            }
        }
        self.raw(
            "attn_q_clip.weight",
            alias([
                "attn.q_l2_clip.scale",
                "attn.q_scale",
                "self_attn.q_l2_clip.scale",
                "self_attn.q_scale",
            ]),
            &[3072],
        )?;
        self.raw(
            "attn_rel_clip.weight",
            alias([
                "attn.rel_l2_clip.scale",
                "attn.r_scale",
                "self_attn.rel_l2_clip.scale",
                "self_attn.rel_scale",
            ]),
            &[384],
        )?;
        let proj = alias([
            "attn.rel_logits_proj.proj",
            "attn.rel_proj",
            "self_attn.rel_logits_proj.proj",
            "self_attn.rel_proj",
        ]);
        self.values(
            "attn_rel_bias.weight",
            transpose(&self.get(proj)?, 1024, false)?,
        )?;
        for name in ["k", "v"] {
            let stem = if local { "attn" } else { "self_attn" };
            let dst = format!("attn_{name}_conv.weight");
            if full {
                let tail = alias([
                    "sconv.static_w",
                    "static",
                    "sconv.static_weight",
                    "sconv.static_weight",
                ]);
                let v = self.get(&format!("{stem}.{name}_{tail}"))?;
                self.values(&dst, transpose(&v, 1024, true)?)?;
            } else {
                let tail = alias([
                    "sconv.weight",
                    "conv",
                    "sconv.conv1d.weight",
                    "sconv.conv.weight",
                ]);
                self.raw(&dst, &format!("{stem}.{name}_{tail}"), &[4096])?;
            }
        }
        self.projection(
            "attn_output.weight",
            alias([
                "attn.wo_ud",
                "attn.o_proj",
                "self_attn.o_proj",
                "self_attn.o_proj",
            ]),
            3072,
        )?;
        self.raw(
            "attn_post_conv.weight",
            alias([
                "attn_sconv.weight",
                "attn_conv",
                "post_attention_convolution.conv1d.weight",
                "attn_sconv.conv.weight",
            ]),
            &[4 * h],
        )?;
        self.raw(
            "ffn_post_conv.weight",
            alias([
                "mlp_sconv.weight",
                "mlp_conv",
                "post_mlp_convolution.conv1d.weight",
                "mlp_sconv.conv.weight",
            ]),
            &[4 * h],
        )?;
        self.raw(
            "ffn_norm.weight",
            if local {
                "mlp_norm.weight"
            } else {
                "post_attention_layernorm.weight"
            },
            &[h],
        )?;
        self.projection(
            "ffn_gate_inp.weight",
            alias([
                "mlp.gate",
                "mlp.router_weight",
                "mlp.gate",
                "mlp.gate_weight",
            ]),
            h,
        )?;
        self.raw(
            "exp_probs_b.bias",
            alias([
                "mlp.gate.bias",
                "mlp.router_bias",
                "mlp.gate.e_score_correction_bias",
                "mlp.e_score_correction_bias",
            ]),
            &[self.layout.experts],
        )?;
        if names == Lm {
            self.experts()?;
        } else {
            let (pair, down) = if names == Vlm {
                ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
            } else {
                ("mlp.experts.w13", "mlp.experts.w2")
            };
            let [gate, up] = self.matrix(pair, h)?.alternate()?;
            self.put("ffn_gate_exps.weight", gate)?;
            self.put("ffn_up_exps.weight", up)?;
            self.projection("ffn_down_exps.weight", down, self.layout.inner)?;
            for (module, key) in [(pair, "gate_up"), (down, "down")] {
                if self.has(&format!("{module}_weight_amax")) {
                    let mut scales = self.get(&format!("{module}_weight_amax"))?;
                    let div = self.get(&format!("{module}_weight_outer_scale_denominator"))?;
                    ensure!(div.len() == 1 && div[0] > 0., "invalid expert scale");
                    for v in &mut scales {
                        *v /= div[0];
                    }
                    self.values(&format!("ffn_{key}_exps.scale"), scales)?;
                }
            }
        }
        if (6..18).contains(&i) {
            self.controllers(names, model, i - 6)?;
        }
        Ok(())
    }
    fn controllers(&mut self, names: Names, model: &str, index: usize) -> Result<()> {
        let h = self.layout.hidden;
        let get = |name: &str| -> Result<Vec<f32>> {
            self.file
                .entry(&format!("{model}{name}"))?
                .floats(self.file)
        };
        let query = match names {
            Release => {
                let a = get("middle_cycle_cross_pass_queries")?;
                let kv = get("middle_cycle_cross_pass_kv_queries")?;
                ensure!(
                    a.len() == 24 * h && kv.len() == 24 * h,
                    "invalid loop queries"
                );
                let i = index * 2 * h;
                [&a[i..i + h], &kv[i..i + 2 * h], &a[i + h..i + 2 * h]].concat()
            }
            OmLx => self.get("loop_message.query")?,
            _ => {
                let v = get(if self.file.has(&format!("{model}message_input.query")) {
                    "message_input.query"
                } else {
                    "message_queries"
                })?;
                v.get(4 * index * h..4 * (index + 1) * h)
                    .context("missing message query")?
                    .to_vec()
            }
        };
        self.values("loop_msg_query.weight", query)?;
        for (gate, (key, control)) in [("q", "attn"), ("k", "k"), ("v", "v"), ("ffn", "mlp")]
            .into_iter()
            .enumerate()
        {
            for (kind, alt, cols, rows) in [
                ("down", "down_proj", 2 * h, 64),
                ("forget", "forget_gate_proj", 64, h),
                ("gain", "message_gate_proj", 64, h),
            ] {
                let dst = format!("loop_{key}_ctrl_{kind}.weight");
                let controller = format!("controllers.{control}.{kind}_weight");
                if self.has(&controller) {
                    self.raw(&dst, &controller, &[cols, rows])?;
                } else if names == OmLx {
                    let down = kind == "down";
                    let all = self.get(if down {
                        "loop_down"
                    } else {
                        "loop_gain_forget"
                    })?;
                    let width = if down { 64 } else { 2 * h };
                    let first = gate * cols * width;
                    let part = all
                        .get(first..first + cols * width)
                        .context("missing loop projection")?;
                    let offset = if kind == "forget" { rows } else { 0 };
                    let slice = part
                        .chunks_exact(width)
                        .flat_map(|r| &r[offset..offset + rows])
                        .copied()
                        .collect::<Vec<_>>();
                    self.put(
                        &dst,
                        Material::values(vec![cols, rows], transpose(&slice, rows, false)?)?,
                    )?;
                } else {
                    let k = if key == "ffn" { "mlp" } else { key };
                    self.raw(
                        &dst,
                        &format!("{k}_message_gate.{alt}.weight"),
                        &[cols, rows],
                    )?;
                }
            }
        }
        Ok(())
    }
}
