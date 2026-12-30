use super::gpu::{Linear, Load, Pass};
use super::{State, Work};
use crate::Buffer;
use anyhow::{ensure, Result};
use bq_tensor::Kind;

pub(super) struct Mixer {
    norm: Buffer,
    down: Linear,
    up: Linear,
    head: bool,
    inject: Option<Buffer>,
}
impl Mixer {
    pub fn load(l: &Load<'_>, section: &str, head: bool) -> Result<Self> {
        let key = if head {
            format!("{section}_down.weight")
        } else {
            format!("{section}_down_inject.weight")
        };
        let (down, inject) = if !head && l.gpu.qwen_tiles() {
            let (down, inject) = l.hc_down(&key)?;
            (down, Some(inject))
        } else {
            (l.linear(&key, 8192, if head { 256 } else { 260 })?, None)
        };
        Ok(Self {
            norm: l.norm(&format!("{section}_norm.weight"), 8192)?,
            down,
            inject,
            up: l.linear(&format!("{section}_up.weight"), 256, 8192)?,
            head,
        })
    }
    pub fn mix(&self, p: &Pass<'_>, b: &Work, qkv: bool, combine: bool) {
        if p.uses_qwen_tiles() {
            p.hc_norm(b, &self.norm, self.inject.as_ref(), combine);
            if p.final_prompt() {
                return p.qwen_column_mix(b, &self.down, &self.up);
            }
            if p.decoding() {
                let table = p.qwen_table();
                p.qwen_project(&self.down, &b.low);
                p.grid("qwen_hc_low", (p.n, 1), 8, &[&b.low, table], &[]);
                p.qwen_project(&self.up, &b.up);
                if qkv {
                    p.grid(
                        "qwen_hc_mix",
                        (8, p.n),
                        8,
                        &[&b.norm, &b.up, &b.mixed, table],
                        &[],
                    );
                } else {
                    p.run("hc_mix", 64, &[&b.norm, &b.up, &b.mixed], &[]);
                }
                return;
            }
        } else {
            p.norm(&b.hidden, &self.norm, &b.norm, 4);
        }
        p.mul(&self.down, &b.norm, &b.low);
        p.run(
            "hc_activate",
            8,
            &[&b.low, &b.active, &b.inject],
            &[if self.head || p.uses_qwen_tiles() {
                256
            } else {
                260
            }],
        );
        if p.uses_qwen_tiles() {
            return p.hc_up(b, &self.up);
        }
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
        p.target_qkv(&b.mixed, &[(&self.qkvz, &b.qkvz), (&self.ba, &b.ba)]);
        if let Some(tiled) = s.tiled {
            let pending = tiled.pending;
            if p.decoding() || pending != 0 {
                let rows = if p.decoding() { p.n } else { 0 };
                assert!(rows <= 8);
                p.grid(
                    "qwen_gdn_decode",
                    (32, 1),
                    16,
                    &[
                        &b.qkvz,
                        &b.ba,
                        &self.conv,
                        &s.conv[ix],
                        &self.a,
                        &self.bias,
                        &self.norm,
                        &s.delta[ix],
                        p.qwen_table(),
                    ],
                    &[pos, rows as u32, pending],
                );
            }
            if p.decoding() {
                return p.qwen_project(&self.out, &b.output);
            }
            self.prefill_delta(p, b, s, ix, pos);
            return p.mul(&self.out, &b.gated, &b.output);
        }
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
                &[
                    &b.norm,
                    &b.ba,
                    b.delta_inputs.as_ref().expect("standard history replay"),
                ],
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

    fn prefill_delta(&self, p: &Pass<'_>, b: &Work, s: &State, ix: usize, pos: u32) {
        let ring = &s.conv[ix];
        let tiled = s.tiled.expect("packed GDN prefill");
        let resume = tiled.prompt && !(pos as usize).is_multiple_of(super::QWEN_TILE_BATCH);
        let params = [
            pos,
            p.n as u32,
            u32::from(tiled.tail != 0),
            u32::from(resume),
        ];
        // Per block: 16 x 8192 bytes of keys and queries, and 32 x 1680
        // bytes of coefficients. The input norm and MoE workspace are free.
        p.grid(
            "qwen_gdn_prepare",
            (16, p.n.div_ceil(16)),
            4,
            &[
                &b.qkvz, &b.ba, &self.conv, ring, &self.a, &self.bias, &b.norm, &b.scratch,
            ],
            &params,
        );
        p.grid(
            "qwen_gdn_scan",
            (128, 1),
            4,
            &[
                &b.qkvz,
                &self.conv,
                ring,
                &b.norm,
                &b.scratch,
                &s.delta[ix],
                &b.context,
            ],
            &params,
        );
        let live = p.n.min(3 + p.n % super::state::BLOCK);
        p.dispatch(
            "commit_taps",
            256,
            live,
            &[&b.qkvz, ring],
            &[pos, (p.n - live) as u32, 12288],
        );
        p.run(
            "qwen_gdn_gate",
            32,
            &[&b.context, &b.qkvz, &self.norm, &b.gated],
            &[],
        );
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
        p.target_qkv(
            &b.mixed,
            &[(&self.q, &b.qkvz), (&self.k, &b.key), (&self.v, &b.value)],
        );
        p.mul(&self.index_k, &b.mixed, &b.index_k);
        if let Some(rotary) = &b.rotary {
            let (freq, rope) = (&rotary.target, &rotary.table);
            let end = pos as usize + p.n;
            let blocks = end / 4;
            let decode = p.decoding();
            // Decode partitions the same logical prefix regardless of tree width.
            // A single 32-token split still uses the one-row output layout.
            let splits = if decode {
                end.div_ceil(32).clamp(2, 16)
            } else {
                1
            };
            let stride = p.n.next_multiple_of(4);
            let params = [pos, p.n as u32, stride as u32, splits as u32];
            p.grid(
                "qwen_qkv",
                (18, p.n),
                8,
                &[
                    &b.qkvz, &b.key, &b.value, &self.qn, &self.kn, rope, &b.query, kv,
                ],
                &params,
            );
            p.grid("qwen_index_key", (p.n, 1), 4, &[&b.index_k, kv], &[pos]);
            if blocks > pos as usize / 4 {
                p.grid(
                    "qwen_index_pool",
                    (p.n, 1),
                    4,
                    &[kv, &self.index_kn, freq],
                    &[pos],
                );
            }
            if blocks > 512 {
                p.mul(&self.index_q, &b.mixed, &b.key);
                p.grid(
                    "qwen_index_queries",
                    (4, p.n),
                    4,
                    &[&b.key, &self.index_qn, rope, &b.value],
                    &[],
                );
                if decode {
                    p.qwen_tree_index(b, kv, pos, blocks);
                } else {
                    p.qwen_prompt_index(b, kv, pos, blocks);
                }
            }
            // Index queries and projection values are dead. The partials
            // reuse the routed-expert scratch, with FP32 statistics in value.
            p.qwen_attend([&b.query, kv, &b.selected, &b.scratch, &b.value], params);
            p.grid(
                "qwen_reduce",
                (16, p.n),
                8,
                &[&b.scratch, &b.value, &b.qkvz, &b.context, p.qwen_table()],
                &params,
            );
            if decode {
                return p.qwen_project(&self.output, &b.output);
            }
            return p.mul(&self.output, &b.context, &b.output);
        }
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
        let moe = Self {
            router: l.linear("ffn_gate_inp.weight", 2048, 256)?,
            gate: l.expert("ffn_gate_exps.weight", 2048, 512)?,
            up: l.expert("ffn_up_exps.weight", 2048, 512)?,
            down: l.expert("ffn_down_exps.weight", 512, 2048)?,
            shared_weight: l.linear("ffn_gate_inp_shexp.weight", 2048, 1)?,
            shared_gate: l.linear("ffn_gate_shexp.weight", 2048, 512)?,
            shared_up: l.linear("ffn_up_shexp.weight", 2048, 512)?,
            shared_down: l.linear("ffn_down_shexp.weight", 512, 2048)?,
        };
        if l.gpu.qwen_tiles() {
            ensure!(
                moe.shared_weight.kind == Kind::F32,
                "expected F32 shared expert gate"
            );
            ensure!(
                moe.gate.kind == moe.up.kind
                    && matches!(
                        (moe.gate.kind, moe.down.kind),
                        (Kind::Q4K, Kind::Q5K | Kind::Q6K) | (Kind::Q5K, Kind::Q6K)
                    )
                    && [
                        moe.shared_gate.kind,
                        moe.shared_up.kind,
                        moe.shared_down.kind
                    ]
                    .iter()
                    .all(|k| *k == Kind::Q8_0),
                "unsupported Qwen4 XL expert quantization"
            );
        }
        Ok(moe)
    }
    fn forward(&self, p: &Pass<'_>, b: &Work, grouped: bool) {
        p.mul(&self.router, &b.mixed, &b.active);
        if p.uses_qwen_tiles() {
            p.qwen_route(b, &self.shared_weight);
            return p.qwen_experts(
                b,
                [&self.gate, &self.up, &self.down],
                [&self.shared_gate, &self.shared_up, &self.shared_down],
                grouped,
            );
        }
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
        if p.uses_qwen_tiles() {
            let params = [p.n as u32, 2048, 4, 4, 3, pos];
            p.grid(
                "qwen_ple_gate",
                (p.n, 1),
                8,
                &[
                    &b.up, &b.output, &b.hidden, &self.kn, &self.qn, &self.cn, &b.qkvz, &b.norm,
                ],
                &params,
            );
            p.grid(
                "qwen_ple_add",
                (p.n, 32),
                8,
                &[&b.hidden, &b.qkvz, &b.norm, &s.ple, &self.conv],
                &params,
            );
            if p.n + 9 > super::CONV_RING {
                let live = p.n.min(9 + p.n % super::state::BLOCK);
                p.dispatch(
                    "qwen_ple_history",
                    256,
                    live,
                    &[&b.norm, &s.ple],
                    &[pos, (p.n - live) as u32],
                );
            }
            return;
        }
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
    previous: bool,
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
            let inputs = b.delta_inputs.as_ref().expect("standard history replay");
            p.dispatch(
                "delta",
                1024,
                1,
                &[
                    inputs,
                    inputs,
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
            previous: index > 0,
            attn_mix: Mixer::load(l, "hc_attn", false)?,
            ffn_mix: Mixer::load(l, "hc_ffn", false)?,
            moe: Moe::load(l)?,
            ple: (index == ple).then(|| Ple::load(l)).transpose()?,
        })
    }
    pub fn attend(
        &self,
        p: &Pass<'_>,
        b: &Work,
        s: &State,
        pos: u32,
        verify: bool,
        tap: Option<u32>,
    ) {
        // The packed stream norm consumes the preceding branch directly.
        // PLE is the one intervening operation that needs a materialized residual.
        if let Some(ple) = &self.ple {
            if p.uses_qwen_tiles() && self.previous {
                p.run("inject", 64, &[&b.hidden, &b.output, &b.inject], &[]);
            }
            ple.forward(p, b, s, pos);
        }
        self.attn_mix
            .mix(p, b, true, self.previous && self.ple.is_none());
        if let Some(index) = tap {
            p.run("tap", 64, &[&b.mixed, &b.taps], &[index]);
        }
        match &self.attention {
            AttentionKind::Linear(layer) => layer.forward(p, b, s, self.slot, pos, verify),
            AttentionKind::Indexed(layer) => layer.forward(p, b, &s.kv[self.slot], pos),
        }
    }
    pub fn feed_forward(&self, p: &Pass<'_>, b: &Work, grouped: bool) {
        if !p.uses_qwen_tiles() {
            p.run("inject", 64, &[&b.hidden, &b.output, &b.inject], &[]);
        }
        self.ffn_mix.mix(p, b, false, true);
        self.moe.forward(p, b, grouped);
        if !p.uses_qwen_tiles() {
            p.run("inject", 64, &[&b.hidden, &b.output, &b.inject], &[]);
        }
    }
}
