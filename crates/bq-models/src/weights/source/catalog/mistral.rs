// SPDX-License-Identifier: Apache-2.0
// Checkpoint aliases from Splash 1.9.3 MuseGlimmerSafetensors and NemoChonkSafetensors.
use super::Bind;
use anyhow::{ensure, Result};

impl Bind<'_> {
    pub(super) fn muse(&mut self) -> Result<()> {
        let h = self.layout.hidden;
        for (dst, src) in [
            ("attn_norm", "input"),
            ("ffn_norm", "pre_feedforward"),
            ("post_attention_norm", "post_attention"),
            ("post_ffw_norm", "post_feedforward"),
        ] {
            self.vector(
                &format!("{dst}.weight"),
                &format!("{src}_layernorm.weight"),
                h,
                true,
            )?;
        }
        for key in ["q", "k", "v", "gate"] {
            self.projection(
                &format!("attn_{key}.weight"),
                &format!("self_attn.{key}_proj"),
                h,
            )?;
        }
        self.values("attn_q_norm.weight", vec![3.87; 128])?;
        self.values("attn_k_norm.weight", vec![1.; 128])?;
        self.projection("attn_output.weight", "self_attn.o_proj", 4096)?;
        self.ffn(self.layout.inner)
    }

    pub(super) fn factor(
        &mut self,
        name: &str,
        src: &str,
        base: f64,
        gain: f64,
        diagonal: bool,
    ) -> Result<()> {
        let x = self.get(src)?;
        ensure!(x.len() == 3, "invalid residual logit count");
        let mut out = vec![0.; if diagonal { 9 } else { 3 }];
        for (i, v) in x.into_iter().enumerate() {
            out[if diagonal { i * 4 } else { i }] =
                (base + gain / (1. + f64::from(-v).exp())) as f32;
        }
        self.values(name, out)
    }
    pub(super) fn nemo(&mut self, i: usize) -> Result<()> {
        let (attention, mix, ffn) = crate::weights::nemo_block(i);
        let h = self.layout.hidden;
        for (dst, src, norm) in [
            ("attn", "attention", "input"),
            ("ffn", "ffn", "post_attention"),
        ] {
            if dst == "ffn" && !ffn {
                continue;
            }
            for (part, key, base, gain) in [
                ("read", "read", 0., 1.),
                ("mix", "retention", 0.9, 0.1),
                ("write", "write", 0., 2.),
            ] {
                self.factor(
                    &format!("hc_{dst}_{part}.weight"),
                    &format!("{src}_wide_residual.{key}_logit"),
                    base,
                    gain,
                    part == "mix",
                )?;
            }
            self.raw(
                &format!("{dst}_norm.weight"),
                &format!("{norm}_layernorm.weight"),
                &[h],
            )?;
        }
        if attention {
            let input = self.matrix("self_attn.qkv_proj", h)?;
            ensure!(input.shape == [h, 4608], "invalid QKV shape");
            for (key, at, n) in [("q", 0, 4096), ("k", 4096, 256), ("v", 4352, 256)] {
                self.put(&format!("attn_{key}.weight"), input.slice(at, n)?)?;
            }
            for (key, source, n) in [("q", "q_input", h), ("k", "k", 128)] {
                for tail in ["weight", "bias"] {
                    self.raw(
                        &format!("indexer.{key}_norm.{tail}"),
                        &format!("self_attn.indexer.{source}_norm.{tail}"),
                        &[n],
                    )?;
                }
            }
            for (k, src) in [
                ("attn_q_b", "wq_b"),
                ("attn_k", "wk"),
                ("proj", "weights_proj"),
            ] {
                self.projection(
                    &format!("indexer.{k}.weight"),
                    &format!("self_attn.indexer.{src}"),
                    h,
                )?;
            }
        } else {
            let input = self.matrix("self_attn.wqkv_gate", h)?;
            ensure!(input.shape == [h, 18432], "invalid delta mixer shape");
            for (key, at, n) in [
                ("q", 0, 3072),
                ("k", 3072, 9216),
                ("v", 12288, 4608),
                ("gate", 16896, 1536),
            ] {
                self.put(&format!("attn_{key}.weight"), input.slice(at, n)?)?;
            }
            let ba = self.matrix("self_attn.w_decay_beta", h)?;
            self.put("ssm_beta.weight", ba.slice(24, 72)?)?;
            self.put("ssm_alpha.weight", ba.slice(0, 24)?)?;
            self.raw("ssm_conv1d.weight", "self_attn.conv1d.weight", &[4, 16896])?;
            self.decay("ssm_a.weight", "self_attn.A_log")?;
            self.raw("ssm_dt.bias", "self_attn.dt_bias", &[24])?;
            self.raw("ssm_norm.weight", "self_attn.o_norm.weight", &[1536])?;
        }
        self.projection(
            "attn_output.weight",
            "self_attn.o_proj",
            if attention { 4096 } else { 1536 },
        )?;
        if ffn {
            let (suffix, stem, width) = if mix {
                ("_shexp", "mlp.shared_experts", 4096)
            } else {
                ("", "mlp", 12288)
            };
            self.projection(&format!("ffn_up{suffix}.weight"), &format!("{stem}.w1"), h)?;
            self.projection(
                &format!("ffn_down{suffix}.weight"),
                &format!("{stem}.w2"),
                width,
            )?;
        }
        if mix {
            self.factor(
                "hc_moe_read.weight",
                "mlp.shortcut_wide_residual.read_logit",
                0.,
                1.,
                false,
            )?;
            self.raw("ffn_pre_exp_norm.weight", "mlp.shortcut_norm.weight", &[h])?;
            self.raw(
                "ffn_routed_norm.weight",
                "mlp.routed_expert_norm.weight",
                &[768],
            )?;
            self.projection("ffn_latent_down.weight", "mlp.routed_expert_down_proj", h)?;
            self.projection("ffn_latent_up.weight", "mlp.routed_expert_up_proj", 768)?;
            self.projection("ffn_gate_inp.weight", "mlp.gate", h)?;
            self.projection("ffn_up_exps.weight", "mlp.switch_mlp.w1", 768)?;
            self.projection("ffn_down_exps.weight", "mlp.switch_mlp.w2", 4096)?;
            self.raw("exp_probs_b.bias", "mlp.router_biases", &[512])?;
        }
        Ok(())
    }
}
