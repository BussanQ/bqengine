//! Qwen4-35B-A3B bindings for the Splash GGUF tiles and hyper-connections.
//! All weights are resident after the one-time layout conversion.
use super::{gguf_tiles::PROJECTIONS, Buffer, Gpu, Linear, Load, Pass};
use crate::text::{Phase, Work, QWEN_TILE_BATCH};
use anyhow::{ensure, Result};
use bq_tensor::{Kind, Matrix};
use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

const QWEN: &str = concat!(
    include_str!("../../../../../kernels/inkling/splash/dense.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/sampling.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/hyper.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/ple.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/route.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/experts.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/attention.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/index.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/tree_index.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/gdn.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/gdn_decode.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/draft.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/draft_attention.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/column.metal"),
    "\n",
    include_str!("../../../../../kernels/qwen4/splash/packed.metal")
);
const KERNELS: &[&str] = &[
    "ink_float_bf16",
    "ink_float_f32",
    "ink_race_partial",
    "ink_race_pick",
    "ink_tree_noise",
    "qwen_column_low",
    "qwen_column_mix",
    "qwen_column_vocab",
    "qwen_prompt_q80",
    "qwen_prompt_af4g64",
    "ink_sg_bf16",
    "ink_matrix_bf16",
    "qwen_ple_gate",
    "qwen_ple_add",
    "qwen_rope",
    "qwen_qkv",
    "qwen_index_key",
    "qwen_index_pool",
    "qwen_index_queries",
    "qwen_index_scores",
    "qwen_index_select",
    "qwen_tree_scores",
    "qwen_tree_select",
    "qwen_lists",
    "qwen_attend1",
    "qwen_attend4",
    "qwen_reduce",
    "qwen_ple_history",
    "qwen_hc_stream",
    "qwen_hc_loaded",
    "qwen_last_row",
    "qwen_hc_up",
    "qwen_hc_low",
    "qwen_hc_mix",
    "qwen_gdn_prepare",
    "qwen_gdn_scan",
    "qwen_gdn_decode",
    "qwen_gdn_gate",
    "qwen_draft_vocab",
    "qwen_draft_ids",
    "qwen_draft_norm",
    "qwen_draft_conv",
    "qwen_draft_rope",
    "qwen_draft_qkv",
    "qwen_draft_window",
    "qwen_draft_attend",
    "qwen_draft_reduce",
    "qwen_route",
    "qwen_groups",
    "qwen_gather",
    "qwen_combine",
    "qwen_gu_q4k",
    "qwen_gu_q5k",
    "qwen_down_q5k",
    "qwen_down_q6k",
    "qwen_chain_q45",
    "qwen_chain_q46",
    "qwen_chain_q56",
];

impl Gpu {
    // Inspect the metadata before allocating packed weights. A different
    // Qwen4 quantization can share the output head and still have different
    // expert planes or dense projections. Never dispatch those as XL.
    pub(in crate::text) fn supports_qwen_xl(
        model: &bq_formats::Weights,
        ple: usize,
    ) -> Result<bool> {
        let kind = |name: &str| -> Result<Kind> {
            Ok(model.tensor(name, model.dimensions(name)?)?.kind())
        };
        if kind("output.weight")? != Kind::Q6K
            || kind("output_hc_down.weight")? != Kind::Q8_0
            || kind("output_hc_up.weight")? != Kind::Q8_0
        {
            return Ok(false);
        }
        for index in 0..40 {
            let weight = |key: &str| kind(&format!("blk.{index}.{key}.weight"));
            let attention: &[&str] = if index % 4 == 3 {
                &["attn_q", "attn_k", "attn_v", "attn_output"]
            } else {
                &["attn_qkv_gate", "ssm_beta_alpha", "ssm_out"]
            };
            let fixed = [
                "hc_attn_down_inject",
                "hc_ffn_down_inject",
                "hc_attn_up",
                "hc_ffn_up",
                "ffn_gate_shexp",
                "ffn_up_shexp",
                "ffn_down_shexp",
            ];
            for name in fixed.iter().chain(attention) {
                if weight(name)? != Kind::Q8_0 {
                    return Ok(false);
                }
            }
            if (index == ple
                && (weight("ple_key")? != Kind::BF16 || weight("ple_value")? != Kind::BF16))
                || (index % 4 == 3
                    && (!matches!(weight("indexer.k_proj")?, Kind::BF16 | Kind::F32)
                        || !matches!(weight("indexer.q_proj")?, Kind::BF16 | Kind::F32)))
                || !matches!(weight("ffn_gate_inp")?, Kind::BF16 | Kind::F32)
                || weight("ffn_gate_inp_shexp")? != Kind::F32
            {
                return Ok(false);
            }
            let gu = weight("ffn_gate_exps")?;
            if gu != weight("ffn_up_exps")?
                || !matches!(
                    (gu, weight("ffn_down_exps")?),
                    (Kind::Q4K, Kind::Q5K | Kind::Q6K) | (Kind::Q5K, Kind::Q6K)
                )
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(in crate::text) fn qwen_tiles(&self) -> bool {
        !self.inkling && self.tiles.is_some()
    }
    pub(in crate::text) fn enable_qwen_tiles(&mut self) -> Result<()> {
        ensure!(!self.inkling, "expected Qwen4 GPU");
        let ring = super::super::CONV_RING;
        self.enable_tiles(
            &format!("#define BQ_QWEN_TILES\n#define BQ_RING {ring}u\n{PROJECTIONS}{QWEN}"),
            KERNELS,
        )
    }
}

impl Load<'_> {
    pub(in crate::text) fn hc_down(&self, key: &str) -> Result<(Linear, Buffer)> {
        let w = self.tensor(key, &[8192, 260])?;
        ensure!(w.kind() == Kind::Q8_0, "expected Q8_0 hyper-connection");
        let bytes = w.kind().stride(w.cols())? * 256;
        let low = Matrix::new(&w.bytes()[..bytes], w.kind(), 8192, 256)?;
        let mut inject = vec![0f32; 4 * 8192];
        for (i, dst) in inject.as_chunks_mut::<8192>().0.iter_mut().enumerate() {
            bq_ops::decode_row(w, 256 + i, dst)?;
        }
        ensure!(
            inject.iter().all(|x| x.is_finite()),
            "nonfinite injection coefficient"
        );
        Ok((self.gpu.linear(low, 256)?, self.gpu.metal.upload(&inject)?))
    }
}

impl Pass<'_> {
    pub(in crate::text) fn uses_qwen_tiles(&self) -> bool {
        self.gpu.qwen_tiles()
    }

    pub(in crate::text) fn hc_norm(
        &self,
        b: &Work,
        norm: &Buffer,
        inject: Option<&Buffer>,
        combine: bool,
    ) {
        let scratch = self.gpu.tiles.as_ref().expect("Qwen4 projection scratch");
        let params = [u32::from(inject.is_some()), u32::from(combine)];
        let matrix = inject.unwrap_or(norm);
        if self.decoding() || self.final_prompt() {
            self.grid(
                "qwen_hc_stream",
                (4, self.n),
                8,
                &[
                    &b.hidden,
                    norm,
                    matrix,
                    &b.norm,
                    &b.inject,
                    &scratch.partials,
                    &scratch.counters,
                    &scratch.table,
                    &b.output,
                ],
                &params,
            );
        } else {
            self.grid(
                "qwen_hc_loaded",
                (self.n, 1),
                16,
                &[&b.hidden, norm, matrix, &b.norm, &b.inject, &b.output],
                &params,
            );
        }
    }

    pub(in crate::text) fn qwen_column_mix(&self, b: &Work, down: &Linear, up: &Linear) {
        let low = down.planes.expect("Qwen4 low");
        self.grid(
            "qwen_column_low",
            (8, 1),
            8,
            &[&b.norm, &down.data, &b.active],
            &[low.second, low.meta],
        );
        let high = up.planes.expect("Qwen4 up");
        self.grid(
            "qwen_column_mix",
            (64, 1),
            8,
            &[&b.active, &up.data, &b.mixed, &b.norm],
            &[high.second, high.meta],
        );
    }

    pub(in crate::text) fn qwen_prompt_vocab(&self, b: &Work, output: &Linear) {
        let h = output.planes.expect("Qwen4 head");
        self.grid(
            "qwen_column_vocab",
            (output.rows as usize / 32, 1),
            8,
            &[&b.mixed, &output.data, b.logits()],
            &[h.second, h.meta],
        );
    }

    pub(in crate::text) fn hc_up(&self, b: &Work, up: &Linear) {
        let layout = up.planes.expect("packed HC up");
        debug_assert_eq!((up.kind, up.cols, up.rows), (Kind::Q8_0, 256, 8192));
        let (whole, groups) = super::gguf_tiles::prompt_groups(self.n);
        self.grid(
            "qwen_hc_up",
            (128 * groups, 1),
            2,
            &[&b.active, &up.data, &b.norm, &b.mixed],
            &[self.n as u32, whole as u32, layout.second, layout.meta],
        );
    }

    pub(in crate::text) fn qwen_attend(&self, buffers: [&Buffer; 5], params: [u32; 4]) {
        use objc2_metal::MTLBuffer;
        let splits = params[3] as usize;
        let (kernel, rows, simds, shared) = if self.decoding() {
            ("qwen_attend1", 1, 4, 18_064)
        } else {
            ("qwen_attend4", 4, 8, 22_960)
        };
        let groups = self.n.div_ceil(rows);
        assert!(groups * splits * 16 * rows * 256 * 4 <= buffers[3].length());
        self.bind(kernel, &buffers, &params);
        // SAFETY: attention.metal verifies both Scratch sizes and declares
        // threadgroup argument 0. Both lengths are multiples of 16.
        unsafe {
            self.encoder.setThreadgroupMemoryLength_atIndex(shared, 0);
        }
        self.launch(2 * splits, groups, simds);
    }

    // Each decode lane shares all finalized 4-token blocks. Only the
    // (at most two) blocks completed by this tree depend on the path.
    pub(in crate::text) fn qwen_tree_index(&self, b: &Work, kv: &Buffer, pos: u32, blocks: usize) {
        use objc2_metal::MTLBuffer;
        let history = pos as usize / 4;
        let tiles = history.div_ceil(32);
        let steps = tiles.div_ceil(256).clamp(1, 8);
        let stride = blocks.next_multiple_of(32);
        let params = [pos, self.n as u32, stride as u32, (stride / 32) as u32];
        assert!(self.n <= 8 && b.value.length() >= 8 * 512 * 2);
        assert!(self.n * stride * 4 <= b.scratch.length());
        self.grid(
            "qwen_tree_scores",
            (tiles.div_ceil(steps) + 1, 1),
            8,
            &[&b.value, kv, &b.scratch],
            &params,
        );
        self.qwen_tree_rank(b, &params);
    }

    fn qwen_tree_rank(&self, b: &Work, params: &[u32; 4]) {
        use objc2_metal::MTLBuffer;
        // The unpooled index projection is dead. Use it for temporary
        // bitmaps before emitting each row's chronological block IDs.
        assert!(self.n * params[3] as usize * 4 <= b.index_k.length());
        self.grid(
            "qwen_tree_select",
            (self.n, 1),
            32,
            &[&b.scratch, &b.index_k, &b.selected],
            params,
        );
    }

    // Score 64 rows at a time as four 16-row matrix products per block
    // tile. Reuse the temporary index projection for the selected bitmaps.
    pub(in crate::text) fn qwen_prompt_index(
        &self,
        b: &Work,
        kv: &Buffer,
        pos: u32,
        blocks: usize,
    ) {
        use objc2_metal::MTLBuffer;
        let stride = blocks.next_multiple_of(32);
        let words = (pos as usize + self.n).div_ceil(128);
        let batch = (b.scratch.length() / 4 / stride / 64) * 64;
        assert!(batch > 0 && self.n * words <= b.key.length() / 4);
        assert!(self.n.next_multiple_of(64) * 512 <= b.value.length() / 2);
        for offset in (0..self.n).step_by(batch) {
            let n = (self.n - offset).min(batch);
            let rows = n.div_ceil(64);
            let tiles = stride / 32;
            let steps = (rows * tiles).div_ceil(256).clamp(1, 8);
            let params = [pos, offset as u32, n as u32, stride as u32, words as u32];
            self.grid(
                "qwen_index_scores",
                (tiles.div_ceil(steps), rows),
                8,
                &[&b.value, kv, &b.scratch],
                &params,
            );
            self.grid(
                "qwen_index_select",
                (n, 1),
                32,
                &[&b.scratch, &b.key],
                &params,
            );
        }
        self.grid(
            "qwen_lists",
            (self.n.div_ceil(4), 1),
            8,
            &[&b.key, &b.selected],
            &[pos, self.n as u32, 0, 0],
        );
    }

    pub(in crate::text) fn qwen_draft_head(&self, b: &Work, w: &Linear, leading: usize) {
        use super::super::{draft::TRAILING, VOCAB};
        const { assert!(VOCAB == 248320 && TRAILING.is_multiple_of(64)) };
        assert!(w.kind == Kind::Q6K && w.rows as usize == VOCAB && w.cols == 2048);
        assert!(leading <= TRAILING && leading.is_multiple_of(64));
        let n = self.n - 1;
        let gap = TRAILING - leading;
        let cols = VOCAB - gap;
        let layout = w.planes.expect("Qwen4 head");
        let scratch = self.gpu.tiles.as_ref().expect("Qwen4 register table");
        let params = [
            n as u32,
            cols as u32,
            leading as u32,
            gap as u32,
            layout.second,
            layout.meta,
        ];
        self.grid(
            "ink_prepare",
            (64, 1),
            4,
            &[&b.mixed, &scratch.table, &scratch.sums],
            &[2048, 1, n as u32],
        );
        self.grid(
            "qwen_draft_vocab",
            (cols / 64, 1),
            4,
            &[&w.data, &scratch.table, &scratch.sums, b.logits()],
            &params,
        );
        self.rank_data(b.logits(), &b.rank, &b.top, n, 16, cols);
        if gap > 0 {
            self.dispatch("qwen_draft_ids", n, 1, &[&b.top], &params);
        }
    }

    pub(in crate::text) fn qwen_route(&self, b: &Work, shared: &Linear) {
        self.grid(
            "qwen_route",
            (self.n, 1),
            8,
            &[
                &b.active,
                &b.mixed,
                &shared.data,
                &b.experts,
                &b.weights,
                &b.shared_weight,
            ],
            &[],
        );
    }

    pub(in crate::text) fn qwen_experts(
        &self,
        b: &Work,
        routed: [&Linear; 3],
        shared: [&Linear; 3],
        grouped: bool,
    ) {
        let scratch = self.gpu.tiles.as_ref().expect("Qwen4 expert scratch");
        let [g, u, d] = routed;
        let [sg, su, sd] = shared;
        let mut params = [0u32; 9];
        params[8] = u32::from(grouped);
        for (chunk, w) in params.as_chunks_mut::<2>().0.iter_mut().zip([g, d, sg, sd]) {
            let layout = w.planes.expect("validated expert");
            chunk.copy_from_slice(&[layout.second, layout.meta]);
        }
        let decode = self.phase == Phase::Decode;
        assert!((1..=if decode { 8 } else { QWEN_TILE_BATCH }).contains(&self.n));
        self.grid(
            "qwen_groups",
            (1, 1),
            8,
            &[
                &b.experts,
                &scratch.tiles,
                &scratch.grid,
                &b.route_groups,
                &scratch.reverse,
            ],
            &[self.n as u32, if decode { 8 } else { 32 }],
        );
        let dispatch = |name: &str, bufs: &[&Buffer], offset: usize| {
            self.bind(name, bufs, &params);
            // SAFETY: qwen_groups produces three aligned indirect dispatch
            // descriptors. A decode tile has <=8 rows, a prompt tile <=32.
            unsafe {
                self.encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    &scratch.grid,offset,MTLSize{width:64,height:1,depth:1});
            }
        };
        // A grouped BF16 matrix fits in the original FP32 expert workspace.
        // Its input is dead by the time the down projection writes its result.
        let x = &b.scratch;
        if decode {
            let kernel = match (g.kind, d.kind) {
                (Kind::Q4K, Kind::Q5K) => "qwen_chain_q45",
                (Kind::Q4K, Kind::Q6K) => "qwen_chain_q46",
                (Kind::Q5K, Kind::Q6K) => "qwen_chain_q56",
                _ => unreachable!("validated Qwen4 experts"),
            };
            dispatch(
                kernel,
                &[
                    &b.mixed,
                    &scratch.tiles,
                    &b.route_groups,
                    &scratch.grid,
                    &g.data,
                    &u.data,
                    &d.data,
                    &sg.data,
                    &su.data,
                    &sd.data,
                    &b.gated,
                    x,
                ],
                32,
            );
        } else {
            let count = 9 * self.n;
            self.grid(
                "qwen_gather",
                (8, count.div_ceil(8)),
                8,
                &[&b.mixed, &b.route_groups, x],
                &[count as u32],
            );
            dispatch(
                if g.kind == Kind::Q4K {
                    "qwen_gu_q4k"
                } else {
                    "qwen_gu_q5k"
                },
                &[
                    x,
                    &scratch.tiles,
                    &b.route_groups,
                    &g.data,
                    &u.data,
                    &sg.data,
                    &su.data,
                    &b.gated,
                ],
                0,
            );
            dispatch(
                if d.kind == Kind::Q5K {
                    "qwen_down_q5k"
                } else {
                    "qwen_down_q6k"
                },
                &[&b.gated, &scratch.tiles, &d.data, &sd.data, x],
                16,
            );
        }
        self.grid(
            "qwen_combine",
            (4, self.n),
            4,
            &[x, &scratch.reverse, &b.weights, &b.shared_weight, &b.output],
            &[self.n as u32],
        );
    }
}

#[cfg(test)]
mod tests;
