use super::{
    gpu::{Linear, Load, Pass},
    state::Visit,
    Buffer, Work, H,
};
use anyhow::{ensure, Result};
use bq_tensor::Kind;

struct Control {
    down: Linear,
    gain: Buffer,
    forget: Buffer,
}
impl Control {
    fn load(l: &Load<'_>, name: &str) -> Result<Self> {
        let key = |op: &str| format!("loop_{name}_ctrl_{op}.weight");
        Ok(Self {
            down: l.linear(&key("down"), 2 * H, 64)?,
            gain: l.values(&key("gain"), &[64, H])?,
            forget: l.values(&key("forget"), &[64, H])?,
        })
    }
    fn apply(&self, p: &Pass<'_>, b: &Work, x: &Buffer) {
        p.run("ink_ctrl_input", 2, &[x, &b.message, &b.control], &[]);
        p.mul(&self.down, &b.control, &b.low);
        p.grid(
            "ink_control",
            (H / 4, p.n.div_ceil(8)),
            4,
            &[x, &b.message, &b.low, &self.gain, &self.forget, &b.adjusted],
            &[p.n as u32],
        );
    }
}
enum Controls {
    Separate(Box<[Control; 4]>),
    Packed(Buffer),
}

impl Controls {
    fn load(l: &Load<'_>) -> Result<Self> {
        if !l.gpu.inkling_tiles() {
            return Ok(Self::Separate(Box::new([
                Control::load(l, "q")?,
                Control::load(l, "k")?,
                Control::load(l, "v")?,
                Control::load(l, "ffn")?,
            ])));
        }
        // Four [down, forget, gain] triples with the same BF16 layout.
        let mut weights = Vec::with_capacity(4 * 4 * 64 * H);
        for name in ["q", "k", "v", "ffn"] {
            for (op, cols, rows) in [("down", 2 * H, 64), ("forget", 64, H), ("gain", 64, H)] {
                let key = format!("{}loop_{name}_ctrl_{op}.weight", l.prefix);
                let matrix = l.model.tensor(&key, &[cols, rows])?;
                let mut row = vec![0.; cols];
                for i in 0..rows {
                    bq_ops::decode_row(matrix, i, &mut row)?;
                    ensure!(row.iter().all(|v| v.is_finite()), "nonfinite gate {key}");
                    weights.extend(row.iter().map(|v| {
                        let bits = v.to_bits();
                        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
                    }));
                }
            }
        }
        Ok(Self::Packed(l.gpu.metal.upload(&weights)?))
    }
}

pub(super) fn mix_norm(
    p: &Pass<'_>,
    b: &Work,
    blocks: u32,
    query: &Buffer,
    norms: [&Buffer; 3],
    queries: u32,
) {
    let n = p.n as u32;
    p.grid(
        "block_residual_mix_norm",
        (p.n, 1),
        18,
        &[
            &b.bank, &b.hidden, query, norms[0], norms[1], norms[2], &b.norm[0], &b.norm[1],
            &b.norm[2],
        ],
        &[
            n,
            H as u32,
            blocks,
            queries,
            n * H as u32,
            n * H as u32,
            (1f32 / 48.).to_bits(),
        ],
    );
}

struct LoopGates {
    query: Buffer,
    ctrl: Controls,
}
struct Global {
    norm_k: Buffer,
    norm_v: Buffer,
    kd: Linear,
    vd: Linear,
}
struct Moe {
    router: Linear,
    bias: Buffer,
    gate_up: Linear,
    scale_up: Buffer,
    down: Linear,
    scale_down: Buffer,
}
impl Moe {
    fn load(l: &Load<'_>) -> Result<Self> {
        let scales = |name: &str| -> Result<_> {
            let name = format!("ffn_{name}_exps.scale");
            if l.model.has_tensor(&format!("{}{name}", l.prefix)) {
                l.values(&name, &[128])
            } else {
                l.gpu.metal.upload(&[1f32; 128])
            }
        };
        // A malformed tensor kind must never reach the low-bit expert shader.
        let stack = |name: &str, cols, allowed: &[Kind]| -> Result<_> {
            let name = format!("ffn_{name}_exps.weight");
            let m = l
                .model
                .tensor(&format!("{}{name}", l.prefix), &[cols, H, 128])?;
            ensure!(
                allowed.contains(&m.kind()),
                "unsupported Inkling {name} type {:?}",
                m.kind()
            );
            l.project(&name, cols, H, Some(128))
        };
        Ok(Self {
            router: l.linear("ffn_gate_inp.weight", H, 128)?,
            bias: l.values("exp_probs_b.bias", &[128])?,
            gate_up: stack(
                "gate_up",
                H,
                &[Kind::Iq1S, Kind::Iq2Xxs, Kind::Iq2Xs, Kind::Iq2S],
            )?,
            scale_up: scales("gate_up")?,
            down: stack("down", 1152, &[Kind::NvFp4, Kind::Q2_0])?,
            scale_down: scales("down")?,
        })
    }
    fn forward(&self, p: &Pass<'_>, b: &Work) {
        p.mul(&self.router, &b.norm[0], &b.mix);
        p.run(
            "ink_route",
            1,
            &[&b.mix, &self.bias, &b.ids, &b.weights],
            &[],
        );
        if p.uses_inkling_tiles() {
            return p.packed_experts(
                &self.gate_up,
                &self.down,
                &self.scale_up,
                &self.scale_down,
                b,
            );
        }
        let tile = p.ink_group();
        if tile > 1 {
            let grids = if tile == 32 { 72 } else { 144 };
            p.dispatch("route_init", 1, 1, &[&b.dispatch], &[grids, grids]);
            p.dispatch(
                "route_group",
                128,
                1,
                &[&b.ids, &b.groups, &b.dispatch],
                &[(p.n * 8) as u32, tile],
            );
        }
        p.ink_experts(&self.gate_up, &b.norm[0], &b.pair, b, false);
        p.run(
            "ink_situ",
            8 * 1152 / 32,
            &[&b.pair, &b.ids, &self.scale_up, &b.gated],
            &[],
        );
        p.ink_experts(&self.down, &b.gated, &b.expert_out, b, true);
        p.run(
            "ink_combine",
            H / 32,
            &[
                &b.expert_out,
                &b.ids,
                &self.scale_down,
                &b.weights,
                &b.output,
            ],
            &[],
        );
    }
}
pub(super) struct Layer {
    pub boundary: bool,
    gates: Option<LoopGates>,
    global: Option<Global>,
    norm: Buffer,
    ffn_norm: Buffer,
    attn_res: Option<Buffer>,
    ffn_res: Buffer,
    q: Linear,
    k: Linear,
    v: Linear,
    gate: Linear,
    o: Linear,
    r: Linear,
    sink: Linear,
    clip: Buffer,
    rel_clip: Buffer,
    bias: Buffer,
    kc: Buffer,
    vc: Buffer,
    attn_conv: Buffer,
    ffn_conv: Buffer,
    moe: Moe,
}
impl Layer {
    pub fn load(l: &Load<'_>, ip: usize) -> Result<Self> {
        let global = if ip % 6 == 5 {
            Some(Global {
                norm_k: l.norm("attn_k_inp_norm.weight", H)?,
                norm_v: l.norm("attn_v_inp_norm.weight", H)?,
                kd: l.linear("attn_k_conv_proj.weight", H, 32)?,
                vd: l.linear("attn_v_conv_proj.weight", H, 32)?,
            })
        } else {
            None
        };
        let norm = l.norm(
            if global.is_some() {
                "attn_q_inp_norm.weight"
            } else {
                "attn_norm.weight"
            },
            H,
        )?;
        let gates = if (6..18).contains(&ip) {
            Some(LoopGates {
                query: l.values("loop_msg_query.weight", &[H, 4])?,
                ctrl: Controls::load(l)?,
            })
        } else {
            None
        };
        let attn_res = if ip == 0 {
            None
        } else if global.is_some() {
            Some(l.values("attn_res_query.weight", &[H, 3])?)
        } else {
            Some(l.norm("attn_res_query.weight", H)?)
        };
        Ok(Self {
            boundary: ip % 6 == 0,
            gates,
            global,
            norm,
            ffn_norm: l.norm("ffn_norm.weight", H)?,
            attn_res,
            ffn_res: l.norm("ffn_res_query.weight", H)?,
            q: l.linear("attn_q.weight", H, 3072)?,
            k: l.linear("attn_k.weight", H, 1024)?,
            v: l.linear("attn_v.weight", H, 1024)?,
            gate: l.linear("attn_gate.weight", H, 3072)?,
            o: l.linear("attn_output.weight", 3072, H)?,
            r: l.linear("attn_rel.weight", H, 384)?,
            sink: l.linear("attn_sink_proj.weight", H, 24)?,
            clip: l.values("attn_q_clip.weight", &[128, 24])?,
            rel_clip: l.values("attn_rel_clip.weight", &[16, 24])?,
            bias: l
                .gpu
                .relative_bias(l.values("attn_rel_bias.weight", &[16, 1024])?)?,
            kc: l.values("attn_k_conv.weight", &[4, 1024])?,
            vc: l.values("attn_v_conv.weight", &[4, 1024])?,
            attn_conv: l.values("attn_post_conv.weight", &[4, H])?,
            ffn_conv: l.values("ffn_post_conv.weight", &[4, H])?,
            moe: Moe::load(l)?,
        })
    }
    fn prepare_tiles(&self, p: &Pass<'_>, b: &Work, blocks: u32, ffn: bool, repeat: bool) {
        let n = p.n as u32;
        let stride = n * H as u32;
        let (query, norms, queries) = if ffn {
            (&self.ffn_res, [&self.ffn_norm; 3], 1)
        } else if let Some(query) = &self.attn_res {
            if let Some(g) = &self.global {
                (query, [&self.norm, &g.norm_k, &g.norm_v], 3)
            } else {
                (query, [&self.norm; 3], 1)
            }
        } else {
            return p.ink_norm(&b.hidden, &self.norm, &b.norm[0]);
        };
        if !repeat {
            return mix_norm(p, b, blocks, query, norms, queries);
        }
        let gates = self.gates.as_ref().expect("validated core");
        let Controls::Packed(weights) = &gates.ctrl else {
            unreachable!("packed gate storage")
        };
        // The attention pass prepares all four messages. FFN overwrites
        // only the mixed input and its inverse RMS, keeping message 3.
        let params = [
            n,
            H as u32,
            blocks,
            queries,
            stride,
            stride,
            (1f32 / 48.).to_bits(),
        ];
        if ffn {
            p.grid(
                "block_residual_mix",
                (p.n, 1),
                18,
                &[&b.bank, &b.hidden, query, &b.pair, &b.low],
                &params,
            );
        } else {
            p.grid(
                "block_residual_mix_messages",
                (p.n, 1),
                18,
                &[
                    &b.bank,
                    &b.hidden,
                    query,
                    &b.pair,
                    &b.low,
                    &b.bank,
                    &gates.query,
                ],
                &params,
            );
        }
        p.message_gates(b, weights, norms, queries, ffn);
    }

    fn prepare(&self, p: &Pass<'_>, b: &Work, blocks: u32, ctrl: usize, repeat: bool) {
        let (query, norm, index, slot) = match ctrl {
            3 => (Some(&self.ffn_res), &self.ffn_norm, 0, 0),
            _ => {
                let (norm, index) = match (&self.global, ctrl) {
                    (Some(g), 1) => (&g.norm_k, 1),
                    (Some(g), 2) => (&g.norm_v, 2),
                    _ => (&self.norm, 0),
                };
                (self.attn_res.as_ref(), norm, index, ctrl)
            }
        };
        let mut input = &b.hidden;
        if let Some(weight) = query {
            // A sliding layer uses the same residual mix for Q, K and V.
            // The per-projection controls leave b.mix intact. Global layers
            // have three distinct queries and the FFN always starts at slot 0.
            if slot == 0 || self.global.is_some() {
                p.run(
                    "ink_mix",
                    1,
                    &[&b.bank, weight, &b.mix],
                    &[p.n as u32, 0, blocks + 1, index],
                );
            }
            input = &b.mix;
        }
        if repeat {
            let gates = self.gates.as_ref().expect("validated core");
            p.run(
                "ink_mix",
                1,
                &[&b.bank, &gates.query, &b.message],
                &[p.n as u32, 5, 2, ctrl as u32],
            );
            let Controls::Separate(controls) = &gates.ctrl else {
                unreachable!("separate gate storage")
            };
            controls[ctrl].apply(p, b, input);
            input = &b.adjusted;
        }
        p.run("ink_norm", 1, &[input, norm, &b.norm[slot]], &[]);
    }
    pub fn forward(&self, p: &Pass<'_>, b: &Work, s: &Visit, pos: u32, blocks: u32, repeat: bool) {
        let n = p.n as u32;
        let global = self.global.is_some();
        let split = global || repeat;
        let save = |x: &Buffer, width: u32, offset: u32| {
            if p.n > 8 {
                p.dispatch(
                    "ink_save",
                    (width / 32) as usize,
                    3,
                    &[x, &s.conv],
                    &[pos, n, width, offset],
                );
            }
        };
        let residual = |conv: &Buffer, offset: u32, replace: bool| {
            if p.uses_inkling_tiles() && p.n > 8 {
                return p.prompt_residual(b, conv, &s.conv, pos, offset, replace);
            }
            p.run(
                if p.uses_inkling_tiles() {
                    "ink_convolve_residual"
                } else {
                    "ink_residual"
                },
                H / 32,
                &[&b.output, conv, &s.conv, &b.hidden],
                &[pos, n, offset, replace as u32],
            );
            save(&b.output, H as u32, offset);
        };
        if p.uses_inkling_tiles() {
            if self.boundary {
                p.dispatch(
                    "ink_boundary",
                    18 * p.n,
                    1,
                    &[&b.hidden, &b.bank],
                    &[n, blocks],
                );
            }
            self.prepare_tiles(p, b, blocks, false, repeat);
        } else {
            p.run("ink_store", 1, &[&b.hidden, &b.bank], &[n, blocks]);
            self.prepare(p, b, blocks, 0, repeat);
            if split {
                for i in 1..3 {
                    self.prepare(p, b, blocks, i, repeat);
                }
            }
        }
        let q = &b.norm[0];
        let k = &b.norm[if split { 1 } else { 0 }];
        let v = &b.norm[if split { 2 } else { 0 }];
        if p.uses_inkling_tiles() {
            p.joint(
                q,
                &[(&self.q, &b.q), (&self.gate, &b.gate), (&self.r, &b.rel)],
            );
            if split {
                p.mul(&self.k, k, &b.k);
                p.mul(&self.v, v, &b.v);
            } else {
                p.joint(k, &[(&self.k, &b.k), (&self.v, &b.v)]);
            }
            p.mul(&self.sink, q, &b.sink);
        } else {
            p.ink_attention_projections(
                [&self.q, &self.k, &self.v, &self.gate, &self.sink],
                [q, k, v],
                b,
            );
            p.mul(&self.r, q, &b.rel);
        }
        if let Some(g) = &self.global {
            p.mul(&g.kd, k, &b.kd);
            p.mul(&g.vd, v, &b.vd);
        }
        let cap = s.capacity as u32;
        p.run(
            if p.uses_inkling_tiles() {
                "ink_convolve_kv"
            } else {
                "ink_kv"
            },
            8,
            &[&b.k, &b.v, &self.kc, &self.vc, &b.kd, &b.vd, &s.conv, &s.kv],
            &[pos, n, cap, global as u32],
        );
        save(&b.k, 1024, 0);
        save(&b.v, 1024, 1024);
        p.run(
            if p.uses_inkling_tiles() {
                "ink_scaled_queries"
            } else {
                "ink_q"
            },
            24,
            &[&b.q, &b.rel, &self.clip, &self.rel_clip],
            &[pos, global as u32],
        );
        if p.uses_inkling_tiles() {
            p.relative(b, &s.kv, &self.bias, pos, cap, global);
        } else {
            p.grid(
                "ink_attention",
                (24, p.n),
                4,
                &[
                    &b.q, &s.kv, &b.rel, &self.bias, &b.sink, &b.gate, &b.context,
                ],
                &[pos, cap, if global { cap } else { 1024 }, n],
            );
        }
        p.mul(&self.o, &b.context, &b.output);
        residual(&self.attn_conv, 2048, self.boundary);
        let blocks = blocks + u32::from(self.boundary);
        if p.uses_inkling_tiles() {
            self.prepare_tiles(p, b, blocks, true, repeat);
        } else {
            p.run("ink_store", 1, &[&b.hidden, &b.bank], &[n, blocks]);
            self.prepare(p, b, blocks, 3, repeat);
        }
        self.moe.forward(p, b);
        if p.uses_inkling_tiles() {
            if p.decoding() {
                return p.reduce_convolution(b, &self.ffn_conv, &s.conv, pos);
            }
            p.reduce_experts(b);
        }
        residual(&self.ffn_conv, 4352, false);
    }
}
