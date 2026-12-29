use super::gpu::{Linear, Load, Pass};
use super::{State, Work};
use crate::Buffer;
use anyhow::Result;

pub(super) struct Mixer {
    norm: Buffer,
    down: Linear,
    up: Linear,
    head: bool,
}
impl Mixer {
    pub fn load(l: &Load<'_>, section: &str, head: bool) -> Result<Self> {
        let down = if head { "down" } else { "down_inject" };
        Ok(Self {
            norm: l.norm(&format!("{section}_norm.weight"), 8192)?,
            down: l.linear(
                &format!("{section}_{down}.weight"),
                8192,
                if head { 256 } else { 260 },
            )?,
            up: l.linear(&format!("{section}_up.weight"), 256, 8192)?,
            head,
        })
    }
    pub fn mix(&self, p: &Pass<'_>, b: &Work) {
        p.norm(&b.hidden, &self.norm, &b.norm, 4);
        p.mul(&self.down, &b.norm, &b.low);
        p.run(
            "hc_activate",
            8,
            &[&b.low, &b.active, &b.inject],
            &[if self.head { 256 } else { 260 }],
        );
        p.mul(&self.up, &b.active, &b.up);
        p.run("hc_mix", 64, &[&b.norm, &b.up, &b.mixed], &[]);
    }
}

struct Recurrent {
    qkvz: Linear,
    ba: Linear,
    conv: Buffer,
    a: Buffer,
    bias: Buffer,
    norm: Buffer,
    out: Linear,
}
impl Recurrent {
    fn load(l: &Load<'_>) -> Result<Self> {
        Ok(Self {
            qkvz: l.linear("attn_qkv_gate.weight", 2048, 12288)?,
            ba: l.linear("ssm_beta_alpha.weight", 2048, 64)?,
            conv: l.values("ssm_conv1d.weight", &[4, 8192])?,
            a: l.norm("ssm_a", 32)?,
            bias: l.norm("ssm_dt.bias", 32)?,
            norm: l.norm("ssm_norm.weight", 128)?,
            out: l.linear("ssm_out.weight", 4096, 2048)?,
        })
    }
    fn forward(&self, p: &Pass<'_>, b: &Work, s: &State, ix: usize, pos: u32, verify: bool) {
        p.mul(&self.qkvz, &b.mixed, &b.qkvz);
        p.mul(&self.ba, &b.mixed, &b.ba);
        p.run(
            "gdn_conv",
            64,
            &[&b.qkvz, &s.conv[ix], &self.conv, &b.norm],
            &[pos, p.n as u32],
        );
        p.commit_taps(&b.qkvz, &s.conv[ix], pos, 3, 12288);
        if verify && p.n > s.slots {
            p.dispatch(
                "remember_delta",
                256,
                s.slots,
                &[&b.norm, &b.ba, &b.delta_inputs],
                &[ix as u32, s.slots as u32],
            );
        }
        p.dispatch(
            "delta",
            1024,
            1,
            &[
                &b.norm,
                &b.ba,
                &self.a,
                &self.bias,
                &s.delta[ix],
                &b.context,
            ],
            &[
                pos,
                s.slots as u32,
                p.n as u32,
                verify as u32,
                s.delta_offset as u32,
            ],
        );
        p.run(
            "delta_gate",
            32,
            &[&b.context, &self.norm, &b.qkvz, &b.gated],
            &[],
        );
        p.mul(&self.out, &b.gated, &b.output);
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    output: Linear,
    qn: Buffer,
    kn: Buffer,
    index_q: Linear,
    index_k: Linear,
    index_qn: Buffer,
    index_kn: Buffer,
}
impl Attention {
    fn load(l: &Load<'_>) -> Result<Self> {
        Ok(Self {
            q: l.linear("attn_q.weight", 2048, 8192)?,
            k: l.linear("attn_k.weight", 2048, 512)?,
            v: l.linear("attn_v.weight", 2048, 512)?,
            output: l.linear("attn_output.weight", 4096, 2048)?,
            qn: l.norm("attn_q_norm.weight", 256)?,
            kn: l.norm("attn_k_norm.weight", 256)?,
            index_q: l.linear("indexer.q_proj.weight", 2048, 512)?,
            index_k: l.linear("indexer.k_proj.weight", 2048, 128)?,
            index_qn: l.norm("indexer.q_norm.weight", 128)?,
            index_kn: l.norm("indexer.k_norm.weight", 128)?,
        })
    }
    fn forward(&self, p: &Pass<'_>, b: &Work, kv: &Buffer, pos: u32) {
        p.mul(&self.q, &b.mixed, &b.qkvz);
        p.mul(&self.k, &b.mixed, &b.key);
        p.mul(&self.v, &b.mixed, &b.value);
        p.mul(&self.index_k, &b.mixed, &b.index_k);
        p.run(
            "attention_pack",
            19,
            &[
                &b.qkvz, &b.key, &b.value, &b.index_k, &self.qn, &self.kn, &b.query, kv,
            ],
            &[pos],
        );
        let blocks = (pos as usize + p.n) / 4;
        let first = pos as usize / 4;
        if blocks > first {
            p.dispatch("index_pool", p.n, 1, &[kv, &self.index_kn], &[pos]);
        }
        if blocks > 512 {
            p.mul(&self.index_q, &b.mixed, &b.key);
            p.run(
                "index_queries",
                4,
                &[&b.key, &self.index_qn, &b.value],
                &[pos],
            );
            p.index(b, kv, pos, blocks);
        }
        p.attend(b, kv, pos, 256);
        p.mul(&self.output, &b.context, &b.output);
    }
}

struct Moe {
    router: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    shared_weight: Linear,
    shared_gate: Linear,
    shared_up: Linear,
    shared_down: Linear,
}
impl Moe {
    fn load(l: &Load<'_>) -> Result<Self> {
        Ok(Self {
            router: l.linear("ffn_gate_inp.weight", 2048, 256)?,
            gate: l.expert("ffn_gate_exps.weight", 2048, 512)?,
            up: l.expert("ffn_up_exps.weight", 2048, 512)?,
            down: l.expert("ffn_down_exps.weight", 512, 2048)?,
            shared_weight: l.linear("ffn_gate_inp_shexp.weight", 2048, 1)?,
            shared_gate: l.linear("ffn_gate_shexp.weight", 2048, 512)?,
            shared_up: l.linear("ffn_up_shexp.weight", 2048, 512)?,
            shared_down: l.linear("ffn_down_shexp.weight", 512, 2048)?,
        })
    }
    fn forward(&self, p: &Pass<'_>, b: &Work) {
        p.mul(&self.router, &b.mixed, &b.active);
        p.run("route8", 1, &[&b.active, &b.experts, &b.weights], &[]);
        p.group_experts(b, &self.gate, &self.down);
        p.routed(&self.gate, &b.mixed, &b.gate, b, false);
        p.routed(&self.up, &b.mixed, &b.up, b, false);
        p.run("swiglu", 128, &[&b.gate, &b.up, &b.gated], &[4096]);
        p.routed(&self.down, &b.gated, &b.scratch, b, true);
        p.mul(&self.shared_weight, &b.mixed, &b.shared_weight);
        p.mul(&self.shared_gate, &b.mixed, &b.gate);
        p.mul(&self.shared_up, &b.mixed, &b.up);
        p.run("swiglu", 16, &[&b.gate, &b.up, &b.gated], &[512]);
        p.mul(&self.shared_down, &b.gated, &b.shared);
        p.run(
            "moe_mix",
            64,
            &[
                &b.scratch,
                &b.weights,
                &b.shared,
                &b.shared_weight,
                &b.output,
            ],
            &[],
        );
    }
}

struct Ple {
    key: Linear,
    value: Linear,
    kn: Buffer,
    qn: Buffer,
    cn: Buffer,
    conv: Buffer,
}
impl Ple {
    fn load(l: &Load<'_>) -> Result<Self> {
        Ok(Self {
            key: l.linear("ple_key.weight", 2048, 8192)?,
            value: l.linear("ple_value.weight", 2048, 2048)?,
            kn: l.norm("ple_norm_key.weight", 8192)?,
            qn: l.norm("ple_norm_query.weight", 8192)?,
            cn: l.norm("ple_norm_conv.weight", 8192)?,
            conv: l.values("ple_conv1d.weight", &[4, 8192])?,
        })
    }
    fn forward(&self, p: &Pass<'_>, b: &Work, s: &State, pos: u32) {
        let input = p.ple_input(b);
        p.mul(&self.key, input, &b.up);
        p.mul(&self.value, input, &b.output);
        p.float_norm(&b.up, &self.kn, &b.norm);
        p.float_norm(&b.hidden, &self.qn, &b.qkvz);
        p.run("ple_gate", 4, &[&b.norm, &b.qkvz, &b.output, &b.up], &[]);
        p.float_norm(&b.up, &self.cn, &b.norm);
        p.run(
            "ple_add",
            256,
            &[&b.hidden, &b.up, &b.norm, &s.ple, &self.conv],
            &[pos, p.n as u32],
        );
        p.commit_taps(&b.norm, &s.ple, pos, 9, 8192);
    }
}

enum AttentionKind {
    Linear(Recurrent),
    Indexed(Attention),
}
pub(super) struct Layer {
    attention: AttentionKind,
    attn_mix: Mixer,
    ffn_mix: Mixer,
    moe: Moe,
    ple: Option<Ple>,
    slot: usize,
}
impl Layer {
    /// Only the recurrent matrices need recomputation. Every other state
    /// already contains the confirmed prefix in consecutive physical rows.
    pub fn replay_delta(&self, p: &Pass<'_>, b: &Work, s: &State, pos: u32) {
        if let AttentionKind::Linear(layer) = &self.attention {
            p.dispatch(
                "delta",
                1024,
                1,
                &[
                    &b.delta_inputs,
                    &b.delta_inputs,
                    &layer.a,
                    &layer.bias,
                    &s.delta[self.slot],
                    &b.context,
                ],
                &[
                    pos,
                    s.slots as u32,
                    p.n as u32,
                    2 + self.slot as u32,
                    s.delta_offset as u32,
                ],
            );
        }
    }

    pub fn load(l: &Load<'_>, index: usize, ple: usize) -> Result<Self> {
        let (attention, slot) = if index % 4 == 3 {
            (AttentionKind::Indexed(Attention::load(l)?), index / 4)
        } else {
            (
                AttentionKind::Linear(Recurrent::load(l)?),
                index - index / 4,
            )
        };
        Ok(Self {
            attention,
            slot,
            attn_mix: Mixer::load(l, "hc_attn", false)?,
            ffn_mix: Mixer::load(l, "hc_ffn", false)?,
            moe: Moe::load(l)?,
            ple: (index == ple).then(|| Ple::load(l)).transpose()?,
        })
    }
    pub fn forward(
        &self,
        p: &Pass<'_>,
        b: &Work,
        s: &State,
        pos: u32,
        verify: bool,
        tap: Option<u32>,
    ) {
        if let Some(ple) = &self.ple {
            ple.forward(p, b, s, pos);
        }
        self.attn_mix.mix(p, b);
        if let Some(index) = tap {
            p.run("tap", 64, &[&b.mixed, &b.taps], &[index]);
        }
        match &self.attention {
            AttentionKind::Linear(layer) => layer.forward(p, b, s, self.slot, pos, verify),
            AttentionKind::Indexed(layer) => layer.forward(p, b, &s.kv[self.slot], pos),
        }
        p.run("inject", 64, &[&b.hidden, &b.output, &b.inject], &[]);
        self.ffn_mix.mix(p, b);
        self.moe.forward(p, b);
        p.run("inject", 64, &[&b.hidden, &b.output, &b.inject], &[]);
    }
}
