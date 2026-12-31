// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 Inkling2LoopTarget, ShortConvolution,
// MessageGate and RelativeAttention.
//! Inkling-2-Mini has 24 sets of weights and 48 applications. Repeated
//! applications share weights, but never their KV or convolution history.
use super::{attention, copy_rows, Epilogue, Linear, Work};
use crate::{
    abi::*,
    gpu::{Buf, Compute, Gpu, Kernel},
    state::{Batch, CHUNK, PAGE, VERIFY},
    weights::{Layer, Mode, Model},
};
use anyhow::Result;
const H: usize = 2304;
const KV: usize = 1024;
const PACKED: usize = 6592;
const MAX_PLANE: usize = CHUNK * H;

// Decode touches a handful of adjacent rows per stack plane. Keep
// these together instead of stepping over an entire prefill chunk.
fn plane(n: usize) -> usize {
    n.next_multiple_of(VERIFY) * H
}
const COLUMNS: usize = 2 * (H + KV);
const STRIDE: usize = 48 * COLUMNS;
const SLOTS: usize = 2048;

fn weight(a: usize) -> usize {
    match a {
        0..=5 => a,
        6..=41 => 6 + (a - 6) % 12,
        _ => a - 24,
    }
}

pub(crate) struct Inkling {
    stack: Buf,
    previous: Buf,
    residual: Buf,
    mixed: Buf,
    gate_rows: Buf,
    sums: Buf,
    gated: Buf,
    squares: Buf,
    counters: Buf,
    inputs: [Buf; 2],
    packed: Buf,
    keys: Buf,
    values: Buf,
    kt: Buf,
    vt: Buf,
    ck: Buf,
    cv: Buf,
    attn: Buf,
    partials: Buf,
    stats: Buf,
    counts: Buf,
    tape: Buf,
}

impl Inkling {
    pub fn new(gpu: &Gpu, lanes: usize, work: &Work) -> Result<Self> {
        // The mixer, relative attention, FFN gate and expert projections
        // execute in order. Mixer outputs cross phase boundaries, as
        // do the counters reset by the final group of a dispatch. Keep
        // these outputs and every recurrent buffer out of the shared space.
        let mut gate = super::Scratch::new(gpu, work.moe.as_ref());
        let mut attention = super::Scratch::new(gpu, work.moe.as_ref());
        let kv = CHUNK * KV * 2;
        Ok(Self {
            stack: gpu.alloc(4 * MAX_PLANE * 2)?,
            previous: gpu.alloc(2 * MAX_PLANE * 2)?,
            residual: gpu.alloc(MAX_PLANE * 4)?,
            mixed: gate.alloc(3 * MAX_PLANE * 4)?,
            gate_rows: gpu.alloc(CHUNK * size_of::<MessageGateRow>())?,
            sums: gate.alloc(3 * 8 * CHUNK * 64 * 4)?,
            gated: gate.alloc(3 * 512 * H * 4)?,
            squares: gate.alloc(3 * 512 * 72 * 4)?,
            counters: gpu.alloc(3 * 512 / 8 * 4)?,
            inputs: [gpu.alloc(MAX_PLANE * 2)?, gpu.alloc(MAX_PLANE * 2)?],
            packed: attention.alloc(CHUNK * PACKED * 2)?,
            keys: attention.alloc(2 * kv)?,
            values: attention.alloc(kv)?,
            kt: attention.alloc(CHUNK * 64 * 2)?,
            vt: attention.alloc(CHUNK * 64 * 2)?,
            ck: attention.alloc(kv)?,
            cv: attention.alloc(kv)?,
            attn: attention.alloc(CHUNK * 3072 * 2)?,
            partials: attention.alloc(SLOTS * 32 * 128 * 4)?,
            stats: attention.alloc(SLOTS * 32 * 2 * 4)?,
            counts: gpu.alloc(SLOTS * 4)?,
            tape: gpu.alloc(lanes * VERIFY * STRIDE * 2)?,
        })
    }

    fn input(&self, w: &Work, a: usize, plane: usize) -> Buf {
        if a < 48 && a.is_multiple_of(6) {
            self.stack.view(weight(a) / 6 * plane * 2, plane * 2)
        } else {
            w.hidden[a % 2].clone()
        }
    }

    pub fn embed(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        head: &Layer,
        ids: &Buf,
        n: usize,
        y: &Buf,
    ) -> Result<()> {
        Linear::embed(p, &head["embedding"], ids, y, n)?;
        w.linear
            .norm(p, n, y, &head["token_embd_norm.weight"], y, false, 1e-6)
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
        let stride = plane(n);
        let moe = w.moe.as_ref().unwrap();
        if let Some(x) = embeddings {
            copy_rows(
                p,
                x,
                &self.stack,
                RowCopyParams {
                    rows: n as u32,
                    width: H as u32,
                    source_stride: H as u32,
                    destination_stride: H as u32,
                    ..Default::default()
                },
            )?;
        } else {
            Linear::embed(p, &m.head["embedding"], &b.ids, &w.hidden[0], n)?;
            w.linear.norm(
                p,
                n,
                &w.hidden[0],
                &m.head["token_embd_norm.weight"],
                &self.stack,
                false,
                1e-6,
            )?;
        }
        for a in 0..48 {
            let i = weight(a);
            let layer = &m.layers[i];
            if matches!(a, 18 | 30) {
                // The two planes are the last pass's intermediate and final blocks.
                copy_rows(
                    p,
                    &self.stack.at(4 * stride),
                    &self.previous,
                    RowCopyParams {
                        rows: n as u32,
                        width: H as u32,
                        source_stride: H as u32,
                        destination_stride: H as u32,
                        ..Default::default()
                    },
                )?;
            }
            let x = self.input(w, a, stride);
            let y = if matches!(a, 17 | 29) {
                self.previous.at(2 * stride)
            } else {
                self.input(w, a + 1, stride)
            };
            w.capture(p, b, a, &x)?;
            let step = Step {
                w,
                b,
                l: layer,
                s: self,
                a,
                full: i % 6 == 5,
                gated: (18..42).contains(&a),
            };
            step.mixer(p, &x)?;
            step.attention(p)?;
            step.ffn_input(p, &x)?;
            moe.experts(
                p,
                &w.linear,
                layer,
                n,
                &w.norm,
                b.decode.then_some((&b.layout, b.lanes())),
            )?;
            if b.decode {
                let [expert, route, weights] = moe.outputs();
                let params = MoeCombineConvolutionParams {
                    combine: moe.combine_params(n, false),
                    convolution: step.conv(2 * KV + H, true, 0),
                };
                p.call(
                    Kernel::from("moe_combine_convolution").extra(&[&b.inputs]),
                    (H / 32, b.lanes()),
                    (32, b.bound),
                    &[
                        expert,
                        route,
                        weights,
                        expert,
                        &layer["ffn_post_conv.weight"],
                        &self.residual,
                        &y,
                        &b.layout,
                        &b.tree,
                        &self.tape,
                    ],
                    &params,
                )?;
            } else {
                moe.combine(p, n, None, &w.branch)?;
                step.post(p, true, Some(&self.residual), &y)?;
            }
        }
        let norm = &m.head["output_norm.weight"];
        let out = &w.final_rows;
        p.call(
            "block_residual_mix_norm",
            n,
            H / 4,
            &[
                &self.stack,
                &w.hidden[0],
                &m.head["output_res_query.weight"],
                norm,
                norm,
                norm,
                out,
                out,
                out,
            ],
            &mix(n, 4, 1, false),
        )?;
        w.capture(p, b, 48, out)
    }

    pub fn fold(&self, p: &mut Compute<'_>, f: &super::Fold<'_>) -> Result<()> {
        let mut params = ShortConvolutionParams {
            rows: f.step as u32,
            channels: STRIDE as u32,
            sequences: 1,
            state_stride: STRIDE as u32,
            captures: 1,
            ..Default::default()
        };
        params.capture_rows[0] = f.rows as u32;
        p.use_buffer(&f.snapshot.cell, true);
        p.call(
            Kernel::from("short_convolution_commit").inline(&f.aux()),
            (3, (STRIDE / 8).div_ceil(64)),
            64,
            &[&self.tape, &f.path, &f.layout],
            &params,
        )
    }

    pub fn commit(&self, p: &mut Compute<'_>, b: &Batch<'_>) -> Result<()> {
        let threads = if 3 * b.lanes() <= 16 { 64 } else { 1024 };
        let params = ShortConvolutionParams {
            rows: b.n as u32,
            channels: STRIDE as u32,
            sequences: b.lanes() as u32,
            state_stride: STRIDE as u32,
            ..Default::default()
        };
        p.call(
            Kernel::from("short_convolution_commit").extra(&[&b.cells]),
            (3, (STRIDE / 8).div_ceil(threads), b.lanes()),
            threads,
            &[&self.tape, &b.paths, &b.layout],
            &params,
        )
    }
}

fn mix(n: usize, stack: usize, queries: usize, messages: bool) -> BlockResidualMixParams {
    BlockResidualMixParams {
        rows: n as u32,
        hidden: H as u32,
        stack: stack as u32,
        queries: queries as u32,
        stack_plane: plane(n) as u32,
        message_plane: if messages { plane(n) as u32 } else { 0 },
        scale: 1. / 48.,
    }
}

struct Step<'a> {
    w: &'a Work,
    b: &'a Batch<'a>,
    l: &'a Layer,
    s: &'a Inkling,
    a: usize,
    full: bool,
    gated: bool,
}

impl Step<'_> {
    fn mixer(&self, p: &mut Compute<'_>, x: &Buf) -> Result<()> {
        let Self { w, l, s, b, .. } = *self;
        let n = b.n;
        if self.a == 0 {
            return w
                .linear
                .norm(p, n, x, &l["attn_norm.weight"], &w.norm, false, 1e-6);
        }
        let norms: [&Buf; 3] = if self.full {
            [
                &l["attn_q_inp_norm.weight"],
                &l["attn_k_inp_norm.weight"],
                &l["attn_v_inp_norm.weight"],
            ]
        } else {
            [&l["attn_norm.weight"]; 3]
        };
        let query = &l["attn_res_query.weight"];
        let outputs = [&w.norm, &s.inputs[0], &s.inputs[1]];
        let params = mix(
            n,
            weight(self.a).div_ceil(6),
            if self.full { 3 } else { 1 },
            self.gated,
        );
        if self.gated {
            p.call(
                "block_residual_mix_messages",
                n,
                H / 4,
                &[
                    &s.stack,
                    x,
                    query,
                    &s.mixed,
                    &s.gate_rows,
                    &s.previous,
                    &l["loop_msg_query.weight"],
                ],
                &params,
            )?;
            self.gates(p, false, norms, outputs)
        } else {
            p.call(
                "block_residual_mix_norm",
                n,
                H / 4,
                &[
                    &s.stack, x, query, norms[0], norms[1], norms[2], outputs[0], outputs[1],
                    outputs[2],
                ],
                &params,
            )
        }
    }

    fn ffn_input(&self, p: &mut Compute<'_>, x: &Buf) -> Result<()> {
        let Self { w, l, s, b, .. } = *self;
        let query = &l["ffn_res_query.weight"];
        let norm = &l["ffn_norm.weight"];
        let params = mix(b.n, weight(self.a) / 6 + 1, 1, false);
        let residual = (!self.a.is_multiple_of(6)).then_some(x);
        if b.decode {
            let combined = BlockResidualMixConvolutionParams {
                mix: params,
                convolution: self.conv(2 * KV, residual.is_some(), 0),
            };
            let (name, u, v) = if self.gated {
                ("block_residual_mix_convolved", &s.mixed, &s.gate_rows)
            } else {
                ("block_residual_mix_norm_convolved", &norm.data, &w.norm)
            };
            p.call(
                Kernel::from(name).extra(&[&b.inputs]),
                b.n,
                H / 4,
                &[
                    &s.stack,
                    &s.residual,
                    query,
                    u,
                    v,
                    &w.branch,
                    &l["attn_post_conv.weight"],
                    residual.unwrap_or(&s.residual),
                    &b.layout,
                    &b.tree,
                    &s.tape,
                ],
                &combined,
            )?;
        } else {
            self.post(p, false, residual, &s.residual)?;
            if self.gated {
                p.call(
                    "block_residual_mix",
                    b.n,
                    H / 4,
                    &[&s.stack, &s.residual, query, &s.mixed, &s.gate_rows],
                    &params,
                )?;
            } else {
                p.call(
                    "block_residual_mix_norm_f32",
                    b.n,
                    H / 4,
                    &[
                        &s.stack,
                        &s.residual,
                        query,
                        norm,
                        norm,
                        norm,
                        &w.norm,
                        &w.norm,
                        &w.norm,
                    ],
                    &params,
                )?;
            }
        }
        if self.gated {
            self.gates(p, true, [norm; 3], [&w.norm; 3])?;
        }
        Ok(())
    }

    fn gates(
        &self,
        p: &mut Compute<'_>,
        ffn: bool,
        norms: [&Buf; 3],
        out: [&Buf; 3],
    ) -> Result<()> {
        let Self { w, l, s, b, .. } = *self;
        let n = b.n;
        let count = if ffn { 1 } else { 3 };
        let cols = if !ffn && self.full { 3 } else { 1 };
        let cores = w.linear.cores;
        let bf = l[if ffn { "ffn_down" } else { "q_down" }].mode == Mode::Bf16;
        let matrix = bf && w.linear.quads && count * n >= 4 * cores;
        let tiles = n.div_ceil(16);
        let splits = (24 * cores)
            .div_ceil(count * tiles)
            .clamp(1, if n > 512 { 8 } else { 18 });
        let small = count * n.div_ceil(8);
        let whole = if w.linear.quads { 8 } else { 24 };
        let slices = if matrix || n > 512 || n * count >= whole * cores {
            1
        } else if 4 * small <= cores && 6 * small > cores {
            4
        } else {
            6
        };
        let args = MessageGateParams {
            rows: n as u32,
            hidden: H as u32,
            gates: count as u32,
            x_stride: (cols * H) as u32,
            state_plane: plane(n) as u32,
            splits: splits as u32,
            slices: slices as u32,
            inputs: if cols == 3 { [0, 1, 2] } else { [0; 3] },
            messages: if ffn { [3, 0, 0] } else { [0, 1, 2] },
        };
        let form = if matrix {
            "matrix"
        } else if bf {
            "bf16"
        } else {
            "f32"
        };
        let gate = |names: [&str; 4]| {
            if ffn {
                [&l[names[3]].data; 3]
            } else {
                [&l[names[0]].data, &l[names[1]].data, &l[names[2]].data]
            }
        };
        let down = gate(["q_down", "k_down", "v_down", "ffn_down"]);
        let forget = gate(["q_forget", "k_forget", "v_forget", "ffn_forget"]);
        let gain = gate(["q_gain", "k_gain", "v_gain", "ffn_gain"]);
        let (grid, threads) = if matrix {
            let workers = count * tiles * splits;
            let each = if workers < 64 {
                1
            } else if workers < 256 {
                2
            } else {
                4
            };
            ((workers.div_ceil(each), 1, 1), 32 * each)
        } else {
            ((count, tiles, splits), 256)
        };
        p.call(
            format!("message_gate_down_{form}_m16").as_str(),
            grid,
            threads,
            &[
                &s.mixed,
                &s.previous,
                &s.gate_rows,
                down[0],
                down[1],
                down[2],
                &s.sums,
            ],
            &args,
        )?;
        let bindings = [
            &s.mixed,
            &s.previous,
            &s.gate_rows,
            &s.sums,
            forget[0],
            forget[1],
            forget[2],
            gain[0],
            gain[1],
            gain[2],
            norms[0],
            norms[1],
            norms[2],
            out[0],
            out[1],
            out[2],
            &s.gated,
            &s.squares,
            &s.counters,
        ];
        let (tile, groups, len, tail) = if slices > 1 {
            (8, 72, 19, "m8_split")
        } else {
            (16, 24, 16, "m16")
        };
        p.call(
            format!("message_gate_apply_{form}_{tail}").as_str(),
            (count, n.div_ceil(tile), slices),
            32 * groups / slices,
            &bindings[..len],
            &args,
        )
    }

    fn conv(&self, column: usize, residual: bool, tile: usize) -> ShortConvolutionParams {
        let pair = column == 0;
        let dynamic = pair && self.full;
        let width = if pair { KV } else { H };
        let start = self.a * COLUMNS;
        ShortConvolutionParams {
            rows: self.b.n as u32,
            channels: width as u32,
            heads: if dynamic { 8 } else { 0 },
            tile_rows: tile as u32,
            residual: residual as u32,
            write_state: (!self.b.decode) as u32,
            tree: self.b.decode as u32,
            sequences: self.b.lanes() as u32,
            state_stride: STRIDE as u32,
            state_column: (start + column) as u32,
            divisor: if dynamic { 3. } else { 5f32.sqrt() },
            dynamic_stride: if dynamic { 64 } else { 0 },
            input_stride: width as u32,
            pair_state_column: if pair { (start + KV) as u32 } else { 0 },
            ..Default::default()
        }
    }

    fn convolution(
        &self,
        p: &mut Compute<'_>,
        name: &str,
        bindings: &[&Buf],
        mut args: ShortConvolutionParams,
    ) -> Result<()> {
        let b = self.b;
        let x = b.bound.div_ceil(args.tile_rows as usize);
        let runs = args.channels as usize / 4;
        let threads = runs
            .next_multiple_of(32)
            .min(if x * b.lanes() <= 16 { 64 } else { 1024 });
        let sets = if args.pair_state_column > 0 { 2 } else { 1 };
        let addresses = if b.decode { &b.inputs } else { &b.cells };
        let mut captures = b
            .seq
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.capture.map(|(at, c)| (i, at, &c.cell)))
            .peekable();
        let mut buffers = [bindings[0]; 15];
        let k = bindings.len();
        buffers[..k].copy_from_slice(bindings);
        loop {
            args.captures = 0;
            for (j, (lane, at, buf)) in captures.by_ref().take(4).enumerate() {
                args.captures += 1;
                args.capture_sequences[j] = lane as u32;
                args.capture_rows[j] = at as u32;
                buffers[k + j] = buf;
            }
            p.call(
                Kernel::from(name).extra(&[addresses]),
                (x, sets * runs.div_ceil(threads), b.lanes()),
                threads,
                &buffers[..k + 4],
                &args,
            )?;
            if captures.peek().is_none() {
                break;
            }
            args.captures_only = 1;
        }
        Ok(())
    }

    fn post(&self, p: &mut Compute<'_>, ffn: bool, residual: Option<&Buf>, y: &Buf) -> Result<()> {
        let (name, key, col) = if ffn {
            ("short_convolution", "ffn_post_conv.weight", 2 * KV + H)
        } else {
            ("short_convolution_sum", "attn_post_conv.weight", 2 * KV)
        };
        let taps = &self.l[key];
        self.convolution(
            p,
            name,
            &[
                &self.w.branch,
                taps,
                taps,
                residual.unwrap_or(taps),
                y,
                &self.b.layout,
                &self.b.tree,
                y,
            ],
            self.conv(col, residual.is_some(), 16),
        )
    }

    fn attention(&self, p: &mut Compute<'_>) -> Result<()> {
        let Self { w, b, l, s, .. } = *self;
        let n = b.n;
        let linear = &w.linear;
        let shared = !self.gated && !self.full;
        let (kx, vx) = if shared {
            (&w.norm, &w.norm)
        } else {
            (&s.inputs[0], &s.inputs[1])
        };
        linear.project(
            p,
            n,
            &w.norm,
            &[
                (&l["attn_q.weight"], 0),
                (&l["attn_gate.weight"], 3072),
                (&l["attn_rel.weight"], 6144),
                (&l["attn_sink_proj.weight"], 6528),
            ],
            &s.packed,
            PACKED,
            Epilogue::Plain,
            false,
        )?;
        let mut args = self.conv(0, false, if b.decode { 1 } else { 16 });
        let (key, value) = (&l["attn_k.weight"], &l["attn_v.weight"]);
        let pair = b.decode
            && shared
            && key.format == value.format
            && !key.is_float()
            && !value.is_float();
        if pair {
            linear.pair(p, n, kx, key, value, &s.keys)?;
            args.input_stride = (2 * KV) as u32;
            args.pair_input_column = KV as u32;
        } else {
            linear.mul(p, n, kx, &l["attn_k.weight"], &s.keys)?;
            linear.mul(p, n, vx, &l["attn_v.weight"], &s.values)?;
        }
        if self.full {
            linear.float(p, n, kx, &l["attn_k_conv_proj.weight"], &s.kt, 64, 0, false)?;
            linear.float(p, n, vx, &l["attn_v_conv_proj.weight"], &s.vt, 64, 0, false)?;
        }
        self.convolution(
            p,
            "short_convolution_pair",
            &[
                &s.keys,
                if pair { &s.keys } else { &s.values },
                &l["attn_k_conv.weight"],
                &l["attn_v_conv.weight"],
                &s.kt,
                &s.vt,
                &s.ck,
                &s.cv,
                &b.layout,
                &b.tree,
                &s.tape,
            ],
            args,
        )?;
        let out = &l["attn_output.weight"];
        let table = linear.table_input(out, n);
        self.relative(p, table)?;
        linear.one(p, n, &s.attn, out, &w.branch, Epilogue::Plain, table)
    }

    fn relative(&self, p: &mut Compute<'_>, table: bool) -> Result<()> {
        let Self {
            w,
            b,
            l,
            s,
            full,
            a,
            ..
        } = *self;
        let layer = if full { a / 6 } else { a - a / 6 };
        let pages = if full { &b.pages } else { &b.sliding };
        let rows = attention::rows(b, layer);
        let kv = b.geom().kv;
        if !b.decode || 3 * b.bound > 32 {
            let name = format!("relative_attention_{kv}_store");
            p.call(
                Kernel::from(name.as_str()).extra(&[pages]),
                (8, b.bound.div_ceil(PAGE), b.lanes()),
                256,
                &[&s.ck, &s.cv, &b.layout],
                &rows,
            )?;
        }
        let linear = &w.linear;
        let layout = if linear.quads { "" } else { "_pairs" };
        let step = if b.decode { "_lanes" } else { "" };
        let window = if full { "" } else { "_w1023" };
        let name = format!("relative_attention_{kv}{layout}{step}{window}");
        let part = attention::Cost::relative(linear.quads);
        let cores = linear.cores;
        let reads = |j: usize| {
            let seq = &b.seq[j];
            let pages = (seq.pos + seq.rows).div_ceil(PAGE);
            let groups = (3 * seq.rows).div_ceil(32) * 8;
            (if full { pages } else { pages.min(33) }, groups)
        };
        let work = (0..b.lanes())
            .map(|j| {
                let (p, g) = reads(j);
                p * g
            })
            .sum::<usize>();
        let mut first = 0;
        while first < b.lanes() {
            let mut args = SplashRelativeAttentionParams {
                attention: SplashAttentionParams {
                    first_sequence: first as u32,
                    rows: rows.rows,
                    trees: rows.trees,
                    kv: rows.kv,
                    ..Default::default()
                },
                writes_table: table as u32,
                low_table: l.low_bias as u32,
                ..Default::default()
            };
            let mut slots = 0;
            for (j, &sequence) in rows.sequence[..b.lanes()].iter().enumerate().skip(first) {
                let (pages, groups) = reads(j);
                let combined = groups.max(work.div_ceil(pages).min(cores));
                let most = (SLOTS / groups).min(pages.div_ceil(2)).clamp(1, 32);
                let splits = part.splits(cores, 128, combined, pages, work, 1, most);
                let end = slots + splits * groups;
                if end > SLOTS {
                    break;
                }
                let d = j - first;
                let attention = &mut args.attention;
                attention.sequences += 1;
                attention.sequence[d] = SplashAttentionSequence {
                    split_count: splits as u32,
                    first_tile: (slots / 8) as u32,
                    first_slot: slots as u32,
                    ..sequence
                };
                attention.tile_sequence[slots / 8..end / 8].fill(d as u8);
                args.passes[d] = 1;
                slots = end;
            }
            p.call(
                Kernel::from(name.as_str()).extra(&[pages]),
                slots,
                128,
                &[
                    &s.packed,
                    &s.ck,
                    &s.cv,
                    &l["attn_q_clip.weight"],
                    &l["attn_rel_clip.weight"],
                    l.bias.as_ref().unwrap(),
                    &s.partials,
                    &s.stats,
                    &s.counts,
                    &s.attn,
                    &linear.table,
                    &linear.sums,
                    &b.tree,
                    &b.layout,
                ],
                &args,
            )?;
            first += args.attention.sequences as usize;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inkling_schedule() {
        let mut uses = [0u32; 24];
        for a in 0..48 {
            let i = weight(a);
            uses[i] += 1;
            assert_eq!(i % 6, a % 6);
            assert!(if i % 6 == 5 {
                a / 6 < 8
            } else {
                a - a / 6 < 40
            });
        }
        assert_eq!(
            uses,
            [1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1]
        );
        assert_eq!(STRIDE * 3 * 2, 1916928);
    }
}
