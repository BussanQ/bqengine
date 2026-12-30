//! Inkling-specific routing, attention and gate dispatch.
use super::{gguf_tiles::PROJECTIONS, Buffer, Gpu, Linear, Pass};
use crate::text::{
    inkling::{Work, EXPERT_TILE_ROWS, TILE_BATCH},
    Phase,
};
use anyhow::{ensure, Result};
use bq_tensor::Kind;
use objc2_metal::{MTLComputeCommandEncoder, MTLSize};
#[cfg(test)]
use {crate::text::Activations, bq_tensor::Matrix};

const INKLING: &str = concat!(
    include_str!("../../../../../kernels/inkling/splash/convolution.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/normalization.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/dense.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/experts.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/gates.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/relative.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/sampling.metal")
);

const KERNELS: &[&str] = &[
    "ink_tile_embed",
    "ink_tile_norm",
    "ink_scaled_queries",
    "ink_convolve_kv",
    "ink_prompt_residual",
    "ink_convolve_residual",
    "ink_float_bf16",
    "ink_float_f32",
    "ink_race_partial",
    "ink_race_pick",
    "ink_tree_noise",
    "ink_boundary",
    "ink_next_pass",
    "block_residual_mix",
    "block_residual_mix_norm",
    "block_residual_mix_messages",
    "ink_gate_down",
    "ink_gate_apply",
    "ink_gate_prefill",
    "ink_bias_table",
    "ink_relative_prompt_window",
    "ink_relative_prompt_full",
    "ink_relative_window",
    "ink_relative_full",
    "ink_relative_tree_window",
    "ink_relative_tree_full",
    "ink_branch_pages",
    "ink_expert_groups",
    "ink_gather_rows",
    "ink_reduce_rows",
    "ink_reduce_convolution",
    "ink_gu_iq1s",
    "ink_gu_iq2xxs",
    "ink_gu_iq2xs",
    "ink_gu_iq2s",
    "ink_down_q20",
    "ink_down_nvfp464",
    "ink_chain_iq1s_q20",
    "ink_chain_iq2xxs_q20",
    "ink_chain_iq2xs_q20",
    "ink_chain_iq2s_q20",
    "ink_chain_iq1s_nvfp464",
    "ink_chain_iq2xxs_nvfp464",
    "ink_chain_iq2xs_nvfp464",
    "ink_chain_iq2s_nvfp464",
];

impl Gpu {
    pub(in crate::text) fn relative_bias(&self, source: Buffer) -> Result<Buffer> {
        if !self.inkling_tiles() {
            return Ok(source);
        }
        let table = self.floats(1152 * 16)?;
        self.execute(1, |p| {
            p.grid(
                "ink_bias_table",
                (1152 * 16 / 128, 1),
                4,
                &[&source, &table],
                &[],
            )
        })?;
        Ok(table)
    }

    pub(in crate::text) fn enable_inkling_tiles(&mut self) -> Result<()> {
        ensure!(self.inkling, "Inkling tiles require BF16 inputs");
        self.enable_tiles(&[PROJECTIONS, INKLING].concat(), KERNELS)
    }
    pub(in crate::text) fn inkling_tiles(&self) -> bool {
        self.inkling && self.tiles.is_some()
    }
}

impl Pass<'_> {
    pub(in crate::text) fn ink_embed(&self, x: &Buffer, weight: &Buffer) {
        if self.uses_inkling_tiles() {
            self.grid("ink_tile_embed", (self.n, 1), 8, &[x, weight], &[]);
        } else {
            self.run("ink_embed", 1, &[x, weight], &[]);
        }
    }

    pub(in crate::text) fn ink_norm(&self, x: &Buffer, weight: &Buffer, dst: &Buffer) {
        if self.uses_inkling_tiles() {
            self.grid("ink_tile_norm", (self.n, 1), 8, &[x, weight, dst], &[]);
        } else {
            self.run("ink_norm", 1, &[x, weight, dst], &[]);
        }
    }

    pub(in crate::text) fn uses_inkling_tiles(&self) -> bool {
        self.gpu.inkling_tiles()
    }
    pub(in crate::text) fn relative(
        &self,
        b: &Work,
        kv: &Buffer,
        bias: &Buffer,
        origin: u32,
        cap: u32,
        global: bool,
    ) {
        let scratch = self.gpu.tiles.as_ref().expect("Inkling attention scratch");
        let mut params = [0u32; 4 + 8 * 3];
        params[..3].copy_from_slice(&[origin, cap, self.n as u32]);
        // A tree whose suffix stays on one page can share every K/V
        // product. At a page seam the logical and physical tokens may
        // fall in different softmax steps, so materialize the branch.
        let tree = self.phase == Phase::Decode
            && self.paths.0[0] != 0
            && origin as usize % 32 + self.n <= 32;
        let mut parts = 0;
        let mut splits = 1;
        if self.phase == Phase::Decode {
            // A chain shares every logical KV page. A sibling starts its own
            // contiguous run. Only the last two pages can differ by branch.
            assert!((1..=8).contains(&self.n));
            if tree {
                for i in 0..self.n {
                    params[7 + i] = (1 << i)
                        | if i == 0 {
                            0
                        } else {
                            params[7 + self.paths.parent(i)]
                        };
                }
            }
            let mut first = 0;
            while first < self.n {
                let mut end = first + 1;
                while end < self.n && (tree || self.paths.parent(end) + 1 == end) {
                    end += 1;
                }
                let depth = self.paths.depth(first);
                let at = 4 + 3 * parts;
                params[at..at + 3].copy_from_slice(&[
                    first as u32,
                    (end - first) as u32,
                    depth as u32,
                ]);
                let pos = origin as usize + depth;
                let begin = if global {
                    0
                } else {
                    pos.saturating_sub(1023) / 128
                };
                splits = splits.max(((pos + end - first).div_ceil(128) - begin).min(32));
                first = end;
                parts += 1;
            }
            params[3] = splits as u32;
            if parts > 1 {
                let rows = ((origin as usize % 32 + self.n).div_ceil(32)) * 32;
                self.dispatch(
                    "ink_branch_pages",
                    rows * 16,
                    parts - 1,
                    &[kv, &b.control],
                    &params,
                );
            }
        } else {
            parts = ((origin as usize * 3) % 32 + 3 * self.n).div_ceil(32);
        }
        let name = match (self.phase, global, tree) {
            (Phase::Prefill, true, _) => "ink_relative_prompt_full",
            (Phase::Prefill, false, _) => "ink_relative_prompt_window",
            (Phase::Decode, true, true) => "ink_relative_tree_full",
            (Phase::Decode, true, false) => "ink_relative_full",
            (Phase::Decode, false, true) => "ink_relative_tree_window",
            (Phase::Decode, false, false) => "ink_relative_window",
        };
        // Before MoE, pair can hold 8 branches x 8 KV heads x 32 splits
        // of 32 fused queries with 128 FP32 components each.
        self.grid(
            name,
            (8 * splits, parts),
            4,
            &[
                &b.q,
                &b.rel,
                kv,
                &b.control,
                bias,
                &b.gate,
                &b.sink,
                &b.context,
                &b.pair,
                &b.message,
                &scratch.counters,
            ],
            &params,
        );
    }

    pub(in crate::text) fn message_gates(
        &self,
        b: &Work,
        weights: &Buffer,
        norms: [&Buffer; 3],
        queries: u32,
        ffn: bool,
    ) {
        let s = self.gpu.tiles.as_ref().expect("Inkling gate scratch");
        let count = if ffn { 1 } else { 3 };
        // Use the same prefill partition at a checkpoint boundary as in
        // a full 512-token batch. Each pass has 12 gate/split pairs.
        let parts = if self.phase == Phase::Decode {
            18
        } else {
            12 / count
        };
        let prefill = self.phase == Phase::Prefill;
        let slices = if prefill {
            1
        } else if ffn {
            6
        } else {
            4
        };
        let hidden = 2304;
        let (k, v) = if queries == 3 { (1, 2) } else { (0, 0) };
        let params = [
            self.n as u32,
            hidden,
            count,
            queries * hidden,
            self.n as u32 * hidden,
            parts,
            slices,
            0,
            k,
            v,
            if ffn { 3 } else { 0 },
            1,
            2,
        ];
        // Before the expert passes, their temporary buffers hold the
        // residual mix and the partial 64-wide gate projections.
        self.grid(
            "ink_gate_down",
            ((count * parts) as usize, self.n.div_ceil(16)),
            8,
            &[&b.pair, &b.bank, &b.low, weights, &b.gated],
            &params,
        );
        self.grid(
            if prefill {
                "ink_gate_prefill"
            } else {
                "ink_gate_apply"
            },
            (
                (count * slices) as usize,
                self.n.div_ceil(if prefill { 16 } else { 8 }),
            ),
            if prefill { 24 } else { (72 / slices) as usize },
            &[
                &b.pair,
                &b.bank,
                &b.low,
                &b.gated,
                weights,
                norms[0],
                norms[1],
                norms[2],
                &b.norm[0],
                &b.norm[1],
                &b.norm[2],
                &b.adjusted,
                &s.counters,
            ],
            &params,
        );
    }

    pub(in crate::text) fn packed_experts(
        &self,
        gu: &Linear,
        down: &Linear,
        scale_up: &Buffer,
        scale_down: &Buffer,
        b: &Work,
    ) {
        let scratch = self.gpu.tiles.as_ref().expect("Inkling expert scratch");
        let gu_layout = gu.planes.expect("packed gate/up");
        let down_layout = down.planes.expect("packed down");
        let decode = self.phase == Phase::Decode;
        assert!((1..=if decode { 8 } else { TILE_BATCH }).contains(&self.n));
        // Long prompts have enough routes per expert to reuse the weight
        // planes over three 16-row fragments instead of two.
        let rows = if decode {
            8
        } else if self.n < 1024 {
            32
        } else {
            EXPERT_TILE_ROWS
        };
        self.grid(
            "ink_expert_groups",
            (1, 1),
            4,
            &[
                &b.ids,
                &scratch.tiles,
                &scratch.grid,
                &b.groups,
                &scratch.reverse,
            ],
            &[(self.n * 8) as u32, rows as u32],
        );
        let dispatch = |name: &str, bufs: &[&Buffer], params: &[u32], offset: usize| {
            self.bind(name, bufs, params);
            // SAFETY: ink_expert_groups writes the 3 aligned grids and initializes
            // all counters. Input and intermediate storage include tail padding.
            unsafe {
                self.encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    &scratch.grid,offset,MTLSize{width:64,height:1,depth:1});
            }
        };
        if decode {
            let name = match (gu.kind, down.kind) {
                (Kind::Iq1S, Kind::Q2_0) => "ink_chain_iq1s_q20",
                (Kind::Iq2Xxs, Kind::Q2_0) => "ink_chain_iq2xxs_q20",
                (Kind::Iq2Xs, Kind::Q2_0) => "ink_chain_iq2xs_q20",
                (Kind::Iq2S, Kind::Q2_0) => "ink_chain_iq2s_q20",
                (Kind::Iq1S, Kind::NvFp4) => "ink_chain_iq1s_nvfp464",
                (Kind::Iq2Xxs, Kind::NvFp4) => "ink_chain_iq2xxs_nvfp464",
                (Kind::Iq2Xs, Kind::NvFp4) => "ink_chain_iq2xs_nvfp464",
                (Kind::Iq2S, Kind::NvFp4) => "ink_chain_iq2s_nvfp464",
                _ => unreachable!("validated expert formats"),
            };
            dispatch(
                name,
                &[
                    &b.norm[0],
                    &scratch.tiles,
                    &b.groups,
                    &scratch.grid,
                    &gu.data,
                    scale_up,
                    &down.data,
                    scale_down,
                    &b.gated,
                    &b.expert_out,
                ],
                &[
                    gu_layout.second,
                    gu_layout.meta,
                    down_layout.second,
                    down_layout.meta,
                ],
                32,
            );
        } else {
            // The intermediate is complete before the down dispatch, so the
            // grouped input can share its backing allocation with the output.
            self.grid(
                "ink_gather_rows",
                (9, self.n),
                8,
                &[&b.norm[0], &b.groups, &b.pair],
                &[],
            );
            let first = match gu.kind {
                Kind::Iq1S => "ink_gu_iq1s",
                Kind::Iq2Xxs => "ink_gu_iq2xxs",
                Kind::Iq2Xs => "ink_gu_iq2xs",
                Kind::Iq2S => "ink_gu_iq2s",
                _ => unreachable!("validated gate/up"),
            };
            let second = if down.kind == Kind::Q2_0 {
                "ink_down_q20"
            } else {
                "ink_down_nvfp464"
            };
            dispatch(
                first,
                &[
                    &b.pair,
                    &scratch.tiles,
                    &b.groups,
                    &gu.data,
                    scale_up,
                    &b.gated,
                ],
                &[gu_layout.second, gu_layout.meta],
                0,
            );
            dispatch(
                second,
                &[
                    &b.gated,
                    &scratch.tiles,
                    &down.data,
                    scale_down,
                    &b.expert_out,
                ],
                &[down_layout.second, down_layout.meta],
                16,
            );
        }
    }

    pub(in crate::text) fn prompt_residual(
        &self,
        b: &Work,
        weights: &Buffer,
        ring: &Buffer,
        pos: u32,
        offset: u32,
        replace: bool,
    ) {
        assert!(self.phase == Phase::Prefill && (9..=TILE_BATCH).contains(&self.n));
        // Each thread carries four channels through 16 successive rows.
        // Spread shorter prompts over more threadgroups.
        let tiles = self.n.div_ceil(16);
        let groups = if tiles <= 16 { 9 } else { 1 };
        self.grid(
            "ink_prompt_residual",
            (groups, tiles),
            18 / groups,
            &[&b.output, weights, ring, &b.hidden],
            &[pos, self.n as u32, offset, replace as u32],
        );
    }

    pub(in crate::text) fn reduce_convolution(
        &self,
        b: &Work,
        weights: &Buffer,
        ring: &Buffer,
        pos: u32,
    ) {
        let scratch = self.gpu.tiles.as_ref().expect("Inkling expert scratch");
        assert!((1..=8).contains(&self.n));
        self.grid(
            "ink_reduce_convolution",
            (72, 1),
            self.n,
            &[
                &b.expert_out,
                &scratch.reverse,
                &b.weights,
                weights,
                ring,
                &b.hidden,
            ],
            &[pos],
        );
    }

    pub(in crate::text) fn reduce_experts(&self, b: &Work) {
        let scratch = self.gpu.tiles.as_ref().expect("Inkling expert scratch");
        self.dispatch(
            "ink_reduce_rows",
            18,
            self.n,
            &[&b.expert_out, &scratch.reverse, &b.weights, &b.output],
            &[],
        );
    }
}

#[cfg(test)]
mod tests;
