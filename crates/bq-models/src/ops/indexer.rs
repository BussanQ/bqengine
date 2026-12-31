// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 BlockIndexer and Qwen4ExpTarget.
//! Qwen sparse attention indexes complete groups of four tokens. The
//! three possible trailing keys belong to the lane, never to a shared page.
use super::Work;
use crate::{
    abi::*,
    gpu::{Buf, Compute, Gpu, Kernel},
    state::{Batch, Geometry, CHUNK, MAX_LANES, VERIFY},
    weights::Layer,
};
use anyhow::Result;

const KEY: usize = 128;
const BYTES: usize = KEY * 2;
const PENDING: usize = 3 * BYTES;
const BLOCK: usize = 4;
const TOP: usize = 512;
const LIST_ROWS: usize = 4;
const LISTS: usize = CHUNK / LIST_ROWS + 2 * MAX_LANES;
pub(super) const STRIDE: usize = LIST_ROWS * TOP + 5;

pub(super) struct Indexer {
    stride: usize,
    score_rows: usize,
    words: usize,
    pending: usize,
    records: Buf,
    query: Buf,
    key: Buf,
    queries: Buf,
    keys: Buf,
    pooled: Buf,
    scores: Buf,
    mask: Buf,
    pub lists: Buf,
    pub counts: Buf,
    pub row_masks: Buf,
}

fn groups(rows: usize, blocks: usize) -> usize {
    let tiles = blocks.div_ceil(32);
    let steps = (rows * tiles).div_ceil(256).clamp(1, 8);
    tiles.div_ceil(steps)
}

impl Indexer {
    pub fn new(gpu: &Gpu, g: Geometry, lanes: usize, context: usize) -> Result<Self> {
        let stride = lanes * VERIFY;
        let words = (context + VERIFY).div_ceil(BLOCK * 32);
        let score_rows = 128;
        let keys = CHUNK.max(g.full * stride);
        Ok(Self {
            stride,
            words,
            score_rows,
            pending: g.model.hidden * 8 * 9,
            records: gpu.alloc(16 * (CHUNK / BLOCK + MAX_LANES))?,
            query: gpu.alloc(CHUNK * KEY * 4 * 4)?,
            key: gpu.alloc(CHUNK * KEY * 4)?,
            queries: gpu.alloc(CHUNK * 4 * BYTES)?,
            keys: gpu.alloc(keys * BYTES)?,
            pooled: gpu.alloc(g.full * stride * BYTES)?,
            scores: gpu.alloc(4 * 32 * words * stride.max(score_rows))?,
            mask: gpu.alloc(CHUNK * words * 4)?,
            lists: gpu.alloc(LISTS * STRIDE * 4)?,
            counts: gpu.alloc(LISTS * 4)?,
            row_masks: gpu.alloc(stride * 4)?,
        })
    }

    pub fn records(&self, b: &Batch<'_>, xyz: Option<&[[u32; 3]]>) {
        let mut output = Vec::with_capacity(CHUNK / 4 + MAX_LANES);
        for lane in &b.seq {
            let count = if b.decode {
                VERIFY / 4
            } else {
                (lane.pos + lane.rows) / BLOCK - lane.pos / BLOCK
            };
            for i in 0..count {
                let first = (lane.pos / BLOCK + i) * BLOCK;
                let pos = (first + lane.rotary).saturating_sub(lane.pos) as u32;
                let rope = xyz
                    .and_then(|x| {
                        first
                            .checked_sub(lane.pos)
                            .and_then(|j| x.get(lane.first + j))
                    })
                    .copied()
                    .unwrap_or([pos; 3]);
                output.push(BlockIndexerBlock {
                    position: first as u32,
                    rope,
                });
            }
        }
        if !output.is_empty() {
            self.records.write(&output);
        }
    }

    pub fn run(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        b: &Batch<'_>,
        layer: usize,
        l: &Layer,
    ) -> Result<[u32; MAX_LANES]> {
        let mut offsets = [u32::MAX; MAX_LANES];
        let sparse = b.seq.iter().any(|s| (s.pos + s.rows) / BLOCK > TOP);
        let keys = if b.decode {
            self.keys.at(layer * self.stride * BYTES)
        } else {
            self.keys.clone()
        };
        if sparse {
            w.linear.one(
                p,
                b.n,
                &w.norm,
                &l["indexer.q_proj.weight"],
                &self.query,
                super::Epilogue::F32,
                false,
            )?;
            w.linear.one(
                p,
                b.n,
                &w.norm,
                &l["indexer.k_proj.weight"],
                &self.key,
                super::Epilogue::F32,
                false,
            )?;
        } else {
            w.linear
                .mul(p, b.n, &w.norm, &l["indexer.k_proj.weight"], &keys)?;
        }
        if b.decode {
            self.verify(p, w, b, layer, l, &keys, sparse)?;
        } else {
            self.prefill(p, w, b, layer, l, &keys, sparse)?;
        }
        if sparse {
            let mut args = SplashAttentionBlockListParams {
                mask_words: self.words as u32,
                stride: STRIDE as u32,
                rows: b.n as u32,
                list_rows: LIST_ROWS as u32,
                ..Default::default()
            };
            let mut first = 0;
            let mut widest = 1;
            for (i, lane) in b.seq.iter().enumerate() {
                if !b.decode && (lane.pos + lane.rows) / BLOCK <= TOP {
                    continue;
                }
                let lists = lane.rows.div_ceil(8) * 2;
                offsets[i] = first as u32;
                args.sequence[args.sequences as usize] = SplashAttentionBlockListSequence {
                    sequence: i as u32,
                    row_bound: lane.rows as u32,
                    first_position: lane.pos as u32,
                    list: first as u32,
                };
                args.sequences += 1;
                first += lists;
                widest = widest.max(lists);
            }
            p.call(
                "attention_block_lists",
                (widest, args.sequences as usize),
                256,
                &[&self.mask, &self.lists, &self.counts, &b.layout],
                &args,
            )?;
        }
        Ok(offsets)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        b: &Batch<'_>,
        layer: usize,
        l: &Layer,
        keys: &Buf,
        sparse: bool,
    ) -> Result<()> {
        let g = b.geom();
        let pending = g.aux() + self.pending + layer * PENDING;
        if sparse {
            p.call(
                "block_indexer_project",
                (b.bound, 5, b.lanes()),
                128,
                &[
                    &self.query,
                    &self.key,
                    &l["indexer.q_norm.weight"],
                    &w.rope.tc,
                    &w.rope.ts,
                    &self.queries,
                    keys,
                    &b.layout,
                ],
                &BlockIndexerProjectParams {
                    sequences: b.lanes() as u32,
                    rows: b.n as u32,
                },
            )?;
        }
        let mut record = 0;
        for lane in &b.seq {
            let start = lane.pos;
            let end = (start + lane.rows) / BLOCK;
            let count = end - start / BLOCK;
            let table = &lane.state.tables[2];
            let keys = keys.at(lane.first * BYTES);
            let prev = lane.state.current().at(pending);
            let mut args = BlockIndexerSequenceParams {
                first_position: start as u32,
                rows: lane.rows as u32,
                blocks: count as u32,
                row_offset: 0,
                top_blocks: TOP as u32,
                mask_words: self.words as u32,
                score_stride: (self.words * 32) as u32,
                index_offset: (layer * g.index_page) as u32,
                rope_scale: w.rope.scale,
            };
            if count > 0 {
                p.call(
                    "block_indexer_pool",
                    count,
                    128,
                    &[
                        &self.records.at(record * 16),
                        &keys,
                        &prev,
                        &l["indexer.k_norm.weight"],
                        &w.rope.target_freq,
                        table,
                    ],
                    &args,
                )?;
                record += count;
            }
            let write = |p: &mut Compute<'_>, dest: &Buf, rows: usize| {
                p.call(
                    "block_indexer_pending",
                    1,
                    128,
                    &[&keys, &prev, &dest.at(pending)],
                    &BlockIndexerPendingParams {
                        first_position: start as u32,
                        retained: rows as u32,
                    },
                )
            };
            write(p, lane.state.next(), lane.rows)?;
            if let Some((rows, snap)) = lane.capture {
                write(p, &snap.cell, rows)?;
            }
            if end <= TOP {
                continue;
            }
            let queries = self.queries.at(lane.first * 4 * BYTES);
            let mask = self.mask.at(lane.first * self.words * 4);
            args.blocks = 0;
            args.rope_scale = 0.;
            for offset in (0..lane.rows).step_by(self.score_rows) {
                let n = (lane.rows - offset).min(self.score_rows);
                args.rows = n as u32;
                args.row_offset = offset as u32;
                for (name, tiles) in [
                    ("block_indexer_score", n / 64),
                    ("block_indexer_score_small", (n % 64).div_ceil(8)),
                ] {
                    if tiles > 0 {
                        p.call(
                            name,
                            (groups(tiles, end), tiles),
                            256,
                            &[&queries, table, &self.scores],
                            &args,
                        )?;
                    }
                }
                p.call(
                    "block_indexer_select",
                    n,
                    1024,
                    &[&self.scores, &mask],
                    &args,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn verify(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        b: &Batch<'_>,
        layer: usize,
        l: &Layer,
        keys: &Buf,
        sparse: bool,
    ) -> Result<()> {
        let mut args = BlockIndexerTreeParams {
            lanes: b.lanes() as u32,
            first_position: b.positions(),
            top_blocks: TOP as u32,
            mask_words: self.words as u32,
            score_stride: (self.words * 32) as u32,
            index_offset: (layer * b.geom().index_page) as u32,
            select_shards: 1,
            ..Default::default()
        };
        let mut pool = args;
        pool.lane_records = (VERIFY / 4) as u32;
        pool.counts[..b.lanes()].fill(pool.lane_records);
        pool.pending_offset = (self.pending + layer * PENDING) as u32;
        pool.rope_scale = w.rope.scale;
        let pooled = self.pooled.at(layer * self.stride * BYTES);
        if !sparse {
            return p.call(
                Kernel::from("block_indexer_pool_tree").extra(&[&b.aux_in]),
                (b.bound, b.lanes()),
                128,
                &[
                    &self.records,
                    keys,
                    &b.tree,
                    &b.layout,
                    &l["indexer.k_norm.weight"],
                    &w.rope.target_freq,
                    &pooled,
                ],
                &pool,
            );
        }
        p.call(
            Kernel::from("block_indexer_project_pool_tree").extra(&[&b.aux_in]),
            (b.bound, 6, b.lanes()),
            128,
            &[
                &self.query,
                &self.key,
                &l["indexer.q_norm.weight"],
                &w.rope.tc,
                &w.rope.ts,
                &self.queries,
                keys,
                &b.layout,
                &self.records,
                &b.tree,
                &l["indexer.k_norm.weight"],
                &w.rope.target_freq,
                &pooled,
            ],
            &BlockIndexerTreeProjectParams {
                tree: pool,
                rows: b.n as u32,
            },
        )?;
        let history = b.seq.iter().map(|s| s.pos / BLOCK).max().unwrap();
        let name = if b.bound > 8 {
            "block_indexer_score_tree16"
        } else {
            "block_indexer_score_tree"
        };
        p.call(
            Kernel::from(name).extra(&[&b.indices]),
            (groups(b.lanes(), history) + 1, 1, b.lanes()),
            256,
            &[&self.queries, &pooled, &b.tree, &b.layout, &self.scores],
            &args,
        )?;
        args.select_shards = 1;
        p.call(
            "block_indexer_select_tree",
            (b.bound, b.lanes()),
            1024,
            &[
                &self.scores,
                &b.tree,
                &b.layout,
                &self.mask,
                &self.row_masks,
                &self.scores,
            ],
            &args,
        )
    }

    pub fn fold(&self, p: &mut Compute<'_>, f: &super::Fold<'_>) -> Result<()> {
        let mut args = BlockIndexerCommitParams {
            lanes: 1,
            layer_rows: self.stride as u32,
            fold_rows: f.rows as u32,
            pending_offset: self.pending as u32,
            ..Default::default()
        };
        args.first_position[0] = f.position as u32;
        p.call(
            Kernel::from("block_indexer_commit").inline(&f.aux()),
            f.state.geom.full,
            128,
            &[&self.keys, &self.pooled, &f.path, &f.layout],
            &args,
        )
    }

    pub fn commit(&self, p: &mut Compute<'_>, b: &Batch<'_>) -> Result<()> {
        let g = b.geom();
        let args = BlockIndexerCommitParams {
            lanes: b.lanes() as u32,
            layer_rows: self.stride as u32,
            index_layer_bytes: g.index_page as u32,
            fold_rows: 0,
            pending_offset: self.pending as u32,
            first_position: b.positions(),
        };
        p.call(
            Kernel::from("block_indexer_commit").extra(&[&b.index_commit]),
            (g.full, b.lanes()),
            128,
            &[&self.keys, &self.pooled, &b.paths, &b.layout],
            &args,
        )
    }
}
