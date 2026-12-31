// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 DFlashDraft, DraftAttention and DraftSelector.
//! DFlash2 maintains a 2048-position ring per layer. A cache mark stores
//! one compressed hidden window. Restoring it reconstructs all the rings.
use super::{copy_rows, Epilogue, Linear, Work};
use crate::{
    abi::*,
    descriptor::{Descriptor, DraftLayout, Layout},
    gpu::{Buf, Compute, Gpu, Kernel},
    state::{Batch, State, CHUNK, VERIFY, WINDOW},
    weights::{Layer, Model},
};
use anyhow::{ensure, Result};
use bq_core::Family;
const SPLITS: usize = 4;
const CANDIDATES: usize = 16;
const SHARDS: usize = 32;
const CHAIN: usize = VERIFY - 1;
const FULL: usize = 248000;
const LEADING: usize = 95744;
const WIDE: usize = 148288;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Calibration {
    pub slope: f32,
    pub bias: [f32; 7],
}
impl Default for Calibration {
    fn default() -> Self {
        Self {
            slope: 0.7,
            bias: [0., -0.35, -0.8, -0.75, -0.75, -0.85, -0.45],
        }
    }
}

#[derive(Default)]
pub(crate) struct Proposal<'a> {
    pub anchor: u32,
    pub history: &'a [u32],
    pub depth: usize,
    pub forced: bool,
    pub chain: &'a [u32],
    pub rates: &'a [[f32; 4]],
    pub chances: &'a [f32],
    pub calibration: Calibration,
    pub temperature: f32,
    pub noise: u64,
}

pub(crate) struct Draft {
    model: Model,
    config: DraftLayout,
    shape: Layout,
    pub tokens: Buf,
    lengths: Buf,
    kv: Buf,
    dynamic: Buf,
    convolved: Buf,
    projection: Buf,
    residual: Buf,
    qkv: Buf,
    attention: Buf,
    keys: Buf,
    values: Buf,
    gate: Buf,
    intermediate: Buf,
    features: Buf,
    partial: Buf,
    scores: Buf,
    pub candidates: Buf,
    unary: Buf,
    chain: Buf,
    rates: Buf,
    pub tree_tokens: Buf,
    pub trees: Buf,
    pub tree_scores: Buf,
    pub sizes: Buf,
    pub caps: Buf,
}

impl Draft {
    pub fn new(gpu: &Gpu, d: &Descriptor, model: Model, lanes: usize) -> Result<Self> {
        let (t, c) = (d.shape, &d.draft);
        let n = lanes * VERIFY;
        let bytes = n * t.hidden * 2;
        let kv = c.kv * 128;
        let q = c.query * 128;
        let candidates = n * CANDIDATES;
        Ok(Self {
            model,
            config: c.clone(),
            shape: t,
            tokens: gpu.alloc(n * 4)?,
            lengths: gpu.alloc(size_of::<DraftAttentionBatchParams>())?,
            kv: gpu.alloc(CHUNK * 2 * kv * 2)?,
            dynamic: gpu.alloc(bytes / 4)?,
            convolved: gpu.alloc(bytes)?,
            projection: gpu.alloc(bytes)?,
            residual: gpu.alloc(bytes)?,
            qkv: gpu.alloc(n * (q + 2 * kv) * 2)?,
            attention: gpu.alloc(n * q * 2 + n * c.query * 130 * 4 * SPLITS)?,
            keys: gpu.alloc(n * kv * 2)?,
            values: gpu.alloc(n * kv * 2)?,
            gate: gpu.alloc(n * c.inner * 2)?,
            intermediate: gpu.alloc(n * c.inner * 2)?,
            features: gpu.alloc(n * 256 * 2)?,
            partial: gpu.alloc(candidates * SHARDS * 4)?,
            scores: gpu.alloc(candidates * (SHARDS + CANDIDATES) * 4)?,
            candidates: gpu.alloc(candidates * 4)?,
            unary: gpu.alloc(candidates * 4)?,
            chain: gpu.alloc(lanes * CHAIN * 4)?,
            rates: gpu.alloc(lanes * CHAIN * 16)?,
            tree_tokens: gpu.alloc(n * 4)?,
            trees: gpu.alloc(n * 8)?,
            tree_scores: gpu.alloc(n * 8)?,
            sizes: gpu.alloc(lanes * 4)?,
            caps: gpu.alloc(n * 4)?,
        })
    }
    pub fn block(&self, w: &Work, lanes: usize) -> usize {
        if lanes == 1 && w.linear.quads && self.config.block == 16 {
            16
        } else {
            8
        }
    }
    fn kv_suffix(&self) -> &'static str {
        if self.config.kv == 2 {
            "_kv2"
        } else if self.config.epsilon == 1e-5 {
            "_e5"
        } else {
            ""
        }
    }
    fn context(&self, p: &mut Compute<'_>, w: &Work, b: &Batch<'_>) -> Result<bool> {
        let h = &self.model.head;
        let n = b.n - b.skip;
        let table = b.decode && w.linear.table_input(&self.model.layers[0]["qkv"], n);
        w.linear.mul(p, n, &w.taps, &h["fc"], &w.branch)?;
        w.linear.norm(
            p,
            n,
            &w.branch,
            &h["hidden_norm"],
            &w.norm,
            table,
            self.config.epsilon,
        )?;
        Ok(table)
    }
    fn window(
        &self,
        p: &mut Compute<'_>,
        name: &str,
        rows: usize,
        start: usize,
        buffers: &[&Buf],
    ) -> Result<()> {
        let width = self.shape.hidden;
        p.call(
            name,
            (rows * (width / 64)).div_ceil(8),
            256,
            buffers,
            &DraftContextWindowParams {
                rows: rows as u32,
                start_position: start as u32,
                width: width as u32,
            },
        )
    }

    pub fn prefill(&self, p: &mut Compute<'_>, w: &Work, b: &Batch<'_>) -> Result<()> {
        if b.skip == b.n {
            return Ok(());
        }
        self.context(p, w, b)?;
        for s in &b.seq {
            let start = w.norm.at(s.first * self.shape.hidden * 2);
            self.window(
                p,
                "prefill_draft_context_store",
                s.rows - b.skip,
                s.pos + b.skip,
                &[&start, &s.state.window],
            )?;
            if let Some((at, saved)) = s.capture {
                self.window(
                    p,
                    "prefill_draft_context_store",
                    at - b.skip,
                    s.pos + b.skip,
                    &[&start, &saved.window],
                )?;
            }
        }
        self.prefill_kv(
            p,
            w,
            b.n - b.skip,
            b.seq
                .iter()
                .map(|s| (s.state, s.first, s.rows - b.skip, s.pos + b.skip)),
        )
    }

    pub fn restore(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        s: &State,
        committed: usize,
    ) -> Result<()> {
        let n = committed.min(WINDOW);
        let start = committed - n;
        w.rope.restore(p, start, n)?;
        self.window(
            p,
            "prefill_draft_context_load",
            n,
            start,
            &[&s.window, &w.norm],
        )?;
        self.prefill_kv(p, w, n, std::iter::once((s, 0, n, start)))
    }

    fn prefill_kv<'a>(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        n: usize,
        spans: impl Iterator<Item = (&'a State, usize, usize, usize)> + Clone,
    ) -> Result<()> {
        let c = &self.config;
        let name = format!("prefill_draft_context_kv{}", self.kv_suffix());
        let width = c.kv * 256;
        let table = w.linear.table_input(&self.model.layers[0]["qkv"], n);
        for (i, l) in self.model.layers.iter().enumerate() {
            let weight = l["qkv"].slice(c.query * 128, width);
            w.linear.one(
                p,
                n,
                &w.norm,
                &weight,
                &self.kv,
                Epilogue::Plain,
                i > 0 && table,
            )?;
            for (state, first, rows, pos) in spans.clone() {
                let [k, v] = state.ring(i);
                let args = DraftContextParams {
                    tokens: rows as u32,
                    start_position: pos as u32,
                };
                p.call(
                    name.as_str(),
                    rows * c.kv,
                    256,
                    &[
                        &self.kv.at(first * width * 2),
                        &l["k_norm"],
                        &w.rope.dc.at(first * 256),
                        &w.rope.ds.at(first * 256),
                        &k,
                        &v,
                    ],
                    &args,
                )?;
            }
        }
        Ok(())
    }

    pub fn commit(&self, p: &mut Compute<'_>, w: &Work, b: &Batch<'_>) -> Result<()> {
        let table = self.context(p, w, b)?;
        for (i, lane) in b.seq.iter().enumerate() {
            self.window(
                p,
                "draft_context_window_commit",
                b.bound,
                lane.pos,
                &[
                    &w.norm,
                    &lane.state.window,
                    &b.paths.at(i * 4),
                    &b.layout.at(i * 8),
                ],
            )?;
        }
        let name = format!("draft_context_kv_commit{}", self.kv_suffix());
        let args = DraftContextBatchParams {
            start_position: b.positions(),
        };
        let c = &self.config;
        for (i, l) in self.model.layers.iter().enumerate() {
            let weight = l["qkv"].slice(c.query * 128, c.kv * 256);
            w.linear
                .one(p, b.n, &w.norm, &weight, &self.kv, Epilogue::Plain, table)?;
            p.call(
                Kernel::from(name.as_str()).extra(&[&b.rings[i]]),
                (b.bound * c.kv, b.lanes()),
                256,
                &[
                    &self.kv,
                    &l["k_norm"],
                    &w.rope.dc,
                    &w.rope.ds,
                    &b.paths,
                    &b.layout,
                ],
                &args,
            )?;
        }
        Ok(())
    }

    pub fn fold(&self, p: &mut Compute<'_>, w: &Work, f: &super::Fold<'_>) -> Result<()> {
        self.window(
            p,
            "draft_context_window_commit",
            f.rows,
            f.position,
            &[&w.norm, &f.snapshot.window, &f.path, &f.layout],
        )
    }

    pub fn propose(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        head: &Layer,
        b: &Batch<'_>,
        lanes: &[Proposal<'_>],
        floor: f32,
    ) -> Result<()> {
        let block = self.block(w, b.lanes());
        let anchors = b.seq.iter().map(|s| s.pos).collect::<Vec<_>>();
        w.rope.draft(p, &anchors, VERIFY)?;
        let args = DraftAttentionBatchParams {
            value_stride: WINDOW as u32,
            lanes: b.lanes() as u32,
            splits: SPLITS as u32,
            cache_length: b.positions(),
        };
        self.lengths.write(&[args]);
        let mut ids = vec![self.config.mask as u32; b.lanes() * block];
        for (row, lane) in ids.chunks_exact_mut(block).zip(lanes) {
            row[0] = lane.anchor;
        }
        self.tokens.write(&ids);
        self.layers(p, w, head, b, block)?;
        self.select(p, w, head, b, lanes, floor)
    }

    /// Launch the next transformer directly from the accepted GPU rows.
    /// Selection still waits for the host to update penalties and lookup.
    pub fn ahead(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        head: &Layer,
        b: &Batch<'_>,
        sample: &super::Sampler,
    ) -> Result<()> {
        let block = self.block(w, b.lanes());
        let params = DraftAheadParams {
            lanes: b.lanes() as u32,
            rows: block as u32,
            mask_token: self.config.mask as u32,
            value_stride: WINDOW as u32,
            splits: SPLITS as u32,
            output_rows: (sample.selected.len / 4) as u32,
            position: b.positions(),
        };
        p.call(
            "draft_ahead",
            1,
            b.lanes() * VERIFY,
            &[
                &sample.retained,
                &b.layout,
                &sample.selected,
                &self.tokens,
                &w.rope.draft_pos,
                &self.lengths,
            ],
            &params,
        )?;
        w.rope.tables(p, 0, b.lanes() * VERIFY)?;
        self.layers(p, w, head, b, block)
    }

    fn layers(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        head: &Layer,
        b: &Batch<'_>,
        block: usize,
    ) -> Result<()> {
        let (c, h) = (&self.config, self.shape.hidden);
        let linear = &w.linear;
        let n = block * b.lanes();
        let first = &w.hidden[0];
        Linear::embed(p, &head["embedding"], &self.tokens, first, n)?;
        if let Some(norm) = head.get("token_embd_norm.weight") {
            linear.norm(p, n, first, norm, first, false, 1e-6)?;
        }
        if let Some(mask) = self.model.head.get("mask") {
            p.call(
                "draft_mask_rows",
                (h.div_ceil(256), block - 1, b.lanes()),
                256,
                &[mask, first],
                &DraftMaskRowsParams {
                    width: h as u32,
                    rows: block as u32,
                },
            )?;
        }
        let suffix = if c.kv == 2 { "_q16kv2" } else { "" };
        let long = if block == 16 { "_r16" } else { "" };
        let eps = if c.epsilon == 1e-5 { "_e5" } else { "" };
        let causal = if c.causal { "_causal" } else { "" };
        let prep = format!("draft_attention_qkv{suffix}{long}{eps}");
        let split = format!("draft_attention_bf16_split{suffix}{long}{causal}");
        let reduce = format!("draft_attention_bf16_reduce{suffix}{long}");
        let groups = c.query * block / 32;
        for (i, l) in self.model.layers.iter().enumerate() {
            for mlp in [false, true] {
                let (x, norm, dynamic, conv, y) = if mlp {
                    (
                        &self.residual,
                        "post_attention_layernorm",
                        "mlp_conv_proj",
                        "mlp_conv",
                        &w.hidden[(i + 1) & 1],
                    )
                } else {
                    (
                        &w.hidden[i & 1],
                        "input_layernorm",
                        "attention_conv_proj",
                        "attention_conv",
                        &self.residual,
                    )
                };
                let table = linear.table_input(&l[dynamic], n);
                linear.norm(p, n, x, &l[norm], &w.norm, table, c.epsilon)?;
                linear.one(
                    p,
                    n,
                    &w.norm,
                    &l[dynamic],
                    &self.dynamic,
                    Epilogue::Plain,
                    table,
                )?;
                let conv_args = DraftConvBatchParams {
                    finish: 0,
                    hidden: h as u32,
                    rows: block as u32,
                };
                let grid = ((block * h).div_ceil(256), b.lanes());
                p.call(
                    "draft_conv",
                    grid,
                    256,
                    &[&w.norm, &self.dynamic, &l[conv], x, &self.convolved],
                    &conv_args,
                )?;
                if mlp {
                    linear.mul(p, n, &self.convolved, &l["gate"], &self.gate)?;
                    linear.one(
                        p,
                        n,
                        &self.convolved,
                        &l["up"],
                        &self.intermediate,
                        Epilogue::Gate(&self.gate),
                        linear.table_input(&l["gate"], n),
                    )?;
                    linear.mul(p, n, &self.intermediate, &l["down"], &self.projection)?;
                } else {
                    linear.mul(p, n, &self.convolved, &l["qkv"], &self.qkv)?;
                    p.call(
                        prep.as_str(),
                        (block * (c.query + c.kv), b.lanes()),
                        256,
                        &[
                            &self.qkv,
                            &self.attention,
                            &l["q_norm"],
                            &l["k_norm"],
                            &w.rope.dc,
                            &w.rope.ds,
                            &self.keys,
                            &self.values,
                        ],
                        &(),
                    )?;
                    p.call(
                        Kernel::from(split.as_str()).extra(&[&b.rings[i]]),
                        (groups, b.lanes(), SPLITS),
                        256,
                        &[&self.attention, &self.keys, &self.values, &self.lengths],
                        &(),
                    )?;
                    p.call(
                        reduce.as_str(),
                        (groups, b.lanes()),
                        256,
                        &[&self.attention, &self.lengths],
                        &(),
                    )?;
                    linear.mul(p, n, &self.attention, &l["out"], &self.projection)?;
                }
                p.call(
                    "draft_conv",
                    grid,
                    256,
                    &[&self.projection, &self.dynamic, &l[conv], x, y],
                    &DraftConvBatchParams {
                        finish: 1,
                        ..conv_args
                    },
                )?;
            }
        }
        Ok(())
    }

    pub fn select(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        head: &Layer,
        b: &Batch<'_>,
        lanes: &[Proposal<'_>],
        floor: f32,
    ) -> Result<()> {
        let block = self.block(w, b.lanes());
        let positions = block - 1;
        let n = lanes.len() * positions;
        let t = self.shape;
        let h = t.hidden;
        let mut shards = 2;
        let resident = 6 * w.linear.cores;
        while shards < SHARDS && resident.pow(2) >= 2 * (shards * 4 * n).pow(2) {
            shards *= 2;
        }
        let mut params = SelectorBatchParams {
            positions: positions as u32,
            lanes: b.lanes() as u32,
            vocabulary: t.tokens() as u32,
            shards: shards as u32,
            ..Default::default()
        };
        let mut tree = DraftTreeParams {
            positions: positions as u32,
            lanes: b.lanes() as u32,
            softcap: if t.family == Family::Inkling { 30. } else { 0. },
            stop_tokens: [u32::MAX; 4],
            ..Default::default()
        };
        tree.stop_tokens[..t.stops().len()].copy_from_slice(t.stops());
        // Pack lanes that need the widest vocabulary first. The narrower
        // runs are a common prefix of those projections.
        let subsets = t.family.is_qwen();
        let mut order = Vec::with_capacity(b.lanes());
        for (i, lane) in lanes.iter().enumerate() {
            let width = if subsets { vocabulary(lane) } else { 0 };
            order.push((width, i));
            params.anchor[i] = lane.anchor;
            tree.anchor[i] = lane.anchor;
            tree.depth[i] = lane.depth.min(CHAIN) as u32;
            tree.children[i] = if lane.forced { 0 } else { 4 };
            tree.slope[i] = lane.calibration.slope;
            tree.intercept[i] = lane.calibration.bias;
            tree.noise[i] = [lane.noise as u32, (lane.noise >> 32) as u32];
            tree.temperature[i] = lane.temperature;
            if !lane.chain.is_empty() {
                ensure!(
                    lane.chain.len() <= CHAIN && lane.rates.len() == lane.chain.len(),
                    "invalid proposal chain"
                );
                tree.chain[i] = lane.chain.len() as u32;
                self.chain.write_at(i * CHAIN * 4, lane.chain);
                self.rates.write_at(i * CHAIN * 16, lane.rates);
            }
        }
        order.sort_by_key(|&(width, _)| std::cmp::Reverse(width));
        let mut place = 0;
        while place < order.len() {
            let first = order[place].1;
            let mut count = 1;
            while place + count < order.len() && order[place + count].1 == first + count {
                count += 1;
            }
            for i in 0..count {
                params.place[first + i] = (place + i) as u8;
            }
            copy_rows(
                p,
                &w.hidden[self.config.layers & 1],
                &w.norm,
                RowCopyParams {
                    rows: count as u32,
                    width: (positions * h) as u32,
                    source_row: first as u32,
                    source_stride: (block * h) as u32,
                    source_column: h as u32,
                    destination_row: place as u32,
                    destination_stride: (positions * h) as u32,
                    destination_column: 0,
                },
            )?;
            place += count;
        }
        let matrix = &head["output.weight"];
        let d = &self.model.head;
        let table = w.linear.table_input(matrix, n);
        w.linear.norm(
            p,
            n,
            &w.norm,
            &d["norm"],
            &w.branch,
            table,
            self.config.epsilon,
        )?;
        let mut offset = 0;
        let mut prepared = table;
        for level in 0..=order[0].0 {
            let count = order.partition_point(|&(k, _)| k >= level);
            let rows = count * positions;
            let (start, leading, tail) = if !subsets {
                (0, t.vocab, 0)
            } else {
                match level {
                    0 => (0, LEADING, t.vocab - FULL),
                    1 => (LEADING, WIDE - LEADING, 0),
                    _ => (WIDE, FULL - WIDE, 0),
                }
            };
            let stride = leading + tail;
            let mut add = |token: usize, tokens: usize, first: usize| {
                params.run[params.runs as usize] = DraftTokenRun {
                    token: token as u32,
                    tokens: tokens as u32,
                    logits: (offset + first) as u32,
                    stride: stride as u32,
                    lanes: count as u32,
                };
                params.runs += 1;
            };
            add(start, leading.min(t.tokens()), 0);
            let y = w.logits.at(offset * 4);
            let x = matrix.slice(start, leading);
            let suffix;
            let mut segments = vec![(&x, 0)];
            if tail != 0 {
                add(FULL, tail, leading);
                suffix = matrix.slice(FULL, tail);
                segments.push((&suffix, leading));
            }
            w.linear.project(
                p,
                rows,
                &w.branch,
                &segments,
                &y,
                stride,
                Epilogue::F32,
                prepared,
            )?;
            if rows < n {
                prepared = false;
            }
            offset += stride * rows.next_multiple_of(if w.linear.quads { 16 } else { 8 });
        }
        w.linear.one(
            p,
            n,
            &w.branch,
            &d["selector"],
            &self.features,
            Epilogue::Plain,
            prepared,
        )?;
        p.call(
            "draft_select_top16_sharded",
            n * shards,
            256,
            &[&w.logits, &self.partial, &self.scores],
            &params,
        )?;
        p.call(
            "draft_select_edges",
            n,
            256,
            &[
                &self.partial,
                &self.scores,
                &self.candidates,
                &self.unary,
                &self.features,
                &d["predecessor"],
                &d["successor"],
            ],
            &params,
        )?;
        p.call(
            "draft_select_tree",
            b.lanes(),
            positions * CANDIDATES,
            &[
                &self.candidates,
                &self.unary,
                &self.scores,
                &self.chain,
                &self.rates,
                &self.tree_tokens,
                &self.trees,
                &self.tree_scores,
                &self.sizes,
                &self.caps,
            ],
            &tree,
        )?;
        self.pack(p, b, floor)
    }

    /// Populate a single branch per lane. Its scores are the cumulative
    /// lookup probabilities. The target still verifies every sampled ID
    /// and updates the draft KV ring with the actual retained rows.
    pub fn copy_only(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        b: &Batch<'_>,
        lanes: &[Proposal<'_>],
        floor: f32,
        prepared: bool,
    ) -> Result<()> {
        if !prepared {
            let anchors = b.seq.iter().map(|s| s.pos).collect::<Vec<_>>();
            w.rope.draft(p, &anchors, VERIFY)?;
        }
        let mut tokens = [0u32; VERIFY];
        let mut rows = [SplashTreeRow::default(); VERIFY];
        let mut scores = [[0f32; 2]; VERIFY];
        for (i, lane) in lanes.iter().enumerate() {
            ensure!(
                lane.chain.len() < VERIFY && lane.chances.len() == lane.chain.len(),
                "invalid lookup branch"
            );
            let mut n = 0;
            for (j, token) in std::iter::once(&lane.anchor).chain(lane.chain).enumerate() {
                if j > 0 && self.shape.stops().contains(token) {
                    break;
                }
                tokens[j] = *token;
                rows[j] = SplashTreeRow {
                    ancestors: (2 << j) - 1,
                    parent: (j as u16).wrapping_sub(1),
                    depth: j as u16,
                };
                scores[j] = if j == 0 {
                    [1., 1.]
                } else {
                    [-1., lane.chances[j - 1]]
                };
                n += 1;
            }
            self.tree_tokens.write_at(i * VERIFY * 4, &tokens[..n]);
            self.trees.write_at(i * VERIFY * 8, &rows[..n]);
            self.tree_scores.write_at(i * VERIFY * 8, &scores[..n]);
            self.caps.write_at(i * VERIFY * 4, &[1f32; VERIFY][..n]);
            self.sizes.write_at(i * 4, &[n as u32]);
        }
        self.pack(p, b, floor)
    }
    fn pack(&self, p: &mut Compute<'_>, b: &Batch<'_>, floor: f32) -> Result<()> {
        p.call(
            "draft_verify_rows",
            1,
            b.lanes() * VERIFY,
            &[
                &self.tree_tokens,
                &self.trees,
                &self.tree_scores,
                &self.sizes,
                &b.ids,
                &b.tree,
                &b.layout,
            ],
            &VerifyRowsParams {
                lanes: b.lanes() as u32,
                rows: b.n as u32,
                lane_cap: b.bound as u32,
                floor,
            },
        )
    }
}

fn vocabulary(lane: &Proposal<'_>) -> usize {
    lane.history
        .iter()
        .rev()
        .take(63)
        .copied()
        .chain(std::iter::once(lane.anchor))
        .map(|token| match token as usize {
            WIDE..FULL => 2,
            LEADING..WIDE => 1,
            _ => 0,
        })
        .max()
        .unwrap_or_default()
}
