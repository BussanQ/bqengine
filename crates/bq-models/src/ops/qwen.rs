// SPDX-License-Identifier: Apache-2.0
// Derived from Splash 1.9.3 Qwen4ExpTarget and ops/PagedAttention.
use super::pager::Pager;
use super::{
    attention,
    gdn::Gdn,
    hyper::{Hyper, Mix},
    indexer::{Indexer, STRIDE},
    ple::Ple,
    Epilogue, Linear, Work,
};
use crate::{
    abi::*,
    gpu::{Buf, Compute, Gpu, Kernel},
    state::{Batch, Geometry, CHUNK, MAX_LANES, PAGE},
    weights::{Layer, Model, Source},
};
use anyhow::{ensure, Result};
use std::cell::RefCell;

pub(crate) struct Qwen {
    hyper: Hyper,
    repeat: Option<super::repeat::Repeat>,
    pub ple: Ple,
    gdn: Gdn,
    index: Indexer,
    attn: SparseAttention,
}
impl Qwen {
    pub fn new(
        gpu: &Gpu,
        g: Geometry,
        src: impl Into<std::rc::Rc<Source>>,
        lanes: usize,
        context: usize,
        ple_bytes: u64,
        work: &Work,
    ) -> Result<Self> {
        let s = g.model;
        // Each invocation starts a separate interval in the same
        // serial command stream. All views from one interval are
        // disjoint. State, residuals and the PLE tape outlive it.
        let scratch = || super::Scratch::new(gpu, work.moe.as_ref());
        Ok(Self {
            repeat: None,
            hyper: Hyper::new(gpu, s.hidden, scratch())?,
            ple: Ple::new(gpu, s, src.into(), ple_bytes, scratch())?,
            gdn: Gdn::new(scratch(), g)?,
            index: Indexer::new(gpu, g, lanes, context)?,
            attn: SparseAttention::new(scratch(), g, lanes)?,
        })
    }
    pub fn staging_slots(pages: usize) -> usize {
        Pager::minimum(pages)
    }
    pub fn configure_pager(&mut self, gpu: &Gpu, g: Geometry, slots: usize) -> Result<()> {
        self.attn.pager = Some(RefCell::new(Pager::new(gpu, g, slots)?));
        Ok(())
    }
    pub fn adapter(
        mut self,
        gpu: &Gpu,
        path: &str,
        plan: Option<&crate::descriptor::LoopPlan>,
        hidden: usize,
    ) -> Result<Self> {
        if let Some(config) = plan {
            self.repeat = Some(super::repeat::Repeat::new(
                gpu,
                std::path::Path::new(path),
                config,
                hidden,
            )?);
        }
        Ok(self)
    }
    pub fn stage(
        &mut self,
        b: &Batch<'_>,
        history: &[&[u32]],
        xyz: Option<&[[u32; 3]]>,
    ) -> Result<()> {
        self.index.records(b, xyz);
        self.ple.stage(b, history)
    }

    pub fn forward(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        m: &Model,
        b: &Batch<'_>,
        embeddings: Option<&Buf>,
    ) -> Result<()> {
        let (h, n, linear) = (&self.hyper, b.n, &w.linear);
        if let Some(x) = embeddings {
            h.init(p, n, x)?;
        } else {
            Linear::embed(p, &m.head["embedding"], &b.ids, &w.hidden[0], n)?;
            h.init(p, n, &w.hidden[0])?;
        }
        let moe = w.moe.as_ref().unwrap();
        let mean = b.geom().model.family == bq_core::Family::FlashNext;
        let mut deferred = false;
        let mut output_rows = n;
        let layers = b.geom().model.layers;
        for i in 0..layers {
            let l = &m.layers[self.repeat.as_ref().map_or(i, |a| a.weight(i))];
            if let Some(r) = self.repeat.as_ref().filter(|r| r.reads(i)) {
                r.apply(p, linear, h, n, i)?;
            }
            if i == 1 {
                // Layer zero has no n-gram dependency. Run it while the
                // host gathers the selected rows of the file-backed table.
                if p.start_prefix()? {
                    b.declare(p);
                }
                self.ple.run(p, w, l, b, &h.streams)?;
            }
            let is_full = i % 4 == 3;
            let first = &l[if is_full { "attn_q.weight" } else { "qkv" }];
            let prepared = linear.table_input(first, n);
            let tap = w.tap(i).filter(|_| mean);
            h.mix(
                p,
                linear,
                l,
                n,
                Mix::Attention(if deferred { i } else { 0 }),
                &w.norm,
                prepared,
            )?;
            if !mean && i > 0 {
                w.capture(p, b, i - 1, &w.norm)?;
            }
            if is_full {
                let layer = i / 4;
                let offsets = self.index.run(p, w, b, layer, l)?;
                // Only the final application can omit all but the last
                // prompt row. Every K and V is still written for reuse.
                let last = !b.decode && i + 1 == layers && tap.is_none();
                self.attn.run(
                    p,
                    w,
                    b,
                    layer,
                    l,
                    &self.index,
                    &offsets,
                    &h.mixer,
                    prepared,
                    last,
                )?;
                if last {
                    h.last(p, b)?;
                    output_rows = b.lanes();
                }
            } else {
                self.gdn.run(
                    p,
                    linear,
                    l,
                    b,
                    i - i / 4,
                    &w.norm,
                    &h.mixer,
                    prepared,
                    None,
                )?;
            }
            deferred =
                i != 0 && tap.is_none() && !self.repeat.as_ref().is_some_and(|r| r.reads(i + 1));
            h.mix(
                p,
                linear,
                l,
                output_rows,
                Mix::Ffn(if deferred { i } else { 0 }),
                &w.norm,
                false,
            )?;
            moe.experts(
                p,
                linear,
                l,
                output_rows,
                &w.norm,
                b.decode.then_some((&b.layout, b.lanes())),
            )?;
            moe.combine(p, output_rows, None, &h.ffn)?;
            if !deferred {
                h.combine(p, output_rows)?;
            }
            if let Some(slot) = tap {
                w.mean(p, b, slot, &h.streams)?;
            }
        }
        let table = b.decode && linear.table_input(&m.head["output.weight"], output_rows);
        h.mix(
            p,
            linear,
            &m.head,
            output_rows,
            Mix::Output(deferred),
            &w.final_rows,
            table,
        )?;
        if !b.decode && output_rows != n {
            for (i, lane) in b.seq.iter().enumerate().rev() {
                let last = lane.first + lane.rows - 1;
                if last != i {
                    super::copy_rows(
                        p,
                        &w.final_rows,
                        &w.final_rows,
                        RowCopyParams {
                            rows: 1,
                            width: w.hidden_size as u32,
                            source_row: i as u32,
                            source_stride: w.hidden_size as u32,
                            destination_row: last as u32,
                            destination_stride: w.hidden_size as u32,
                            ..Default::default()
                        },
                    )?;
                }
            }
        }
        Ok(())
    }

    pub fn fold(&self, p: &mut Compute<'_>, f: &super::Fold<'_>) -> Result<()> {
        p.use_buffer(&f.snapshot.cell, true);
        self.ple.fold(p, f)?;
        self.index.fold(p, f)
    }

    pub fn commit(&self, p: &mut Compute<'_>, b: &Batch<'_>) -> Result<()> {
        self.ple.commit(p, b)?;
        self.index.commit(p, b)
    }
}

const SLOTS: usize = 512;
struct SparseAttention {
    pager: Option<RefCell<Pager>>,
    packed: Buf,
    queries: Buf,
    hidden: Buf,
    partials: Buf,
    stats: Buf,
}
impl SparseAttention {
    fn new(mut scratch: super::Scratch<'_>, g: Geometry, lanes: usize) -> Result<Self> {
        let s = g.model;
        let width = s.query * s.dim;
        let staged = CHUNK + lanes * (PAGE - 1);
        let heads = SLOTS * 8 * (s.query / s.kv);
        Ok(Self {
            pager: None,
            packed: scratch.alloc(CHUNK * 2 * (width + s.kv * s.dim) * 2)?,
            queries: scratch.alloc(staged * width * 2)?,
            hidden: scratch.alloc(CHUNK * width * 2)?,
            partials: scratch.alloc(heads * s.dim * 4)?,
            stats: scratch.alloc(heads * 2 * 4)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        p: &mut Compute<'_>,
        w: &Work,
        b: &Batch<'_>,
        layer: usize,
        l: &Layer,
        index: &Indexer,
        lists: &[u32; MAX_LANES],
        y: &Buf,
        prepared: bool,
        last: bool,
    ) -> Result<()> {
        let g = b.geom();
        let s = g.model;
        let group = s.query / s.kv;
        let q = s.query * s.dim * 2;
        let k = s.kv * s.dim;
        let suffix = if group == 8 {
            "_kv2_g8_vt"
        } else {
            "_kv2_g12_vt"
        };
        w.linear.project(
            p,
            b.n,
            &w.norm,
            &[
                (&l["attn_q.weight"], 0),
                (&l["attn_k.weight"], q),
                (&l["attn_v.weight"], q + k),
            ],
            &self.packed,
            q + 2 * k,
            Epilogue::Plain,
            prepared,
        )?;
        let all = attention::rows(b, layer);
        let name = format!("attention_{}_qkv{suffix}_f32", g.kv);
        p.call(
            Kernel::from(name.as_str()).extra(&[&b.pages]),
            (s.query + s.kv, b.bound, b.lanes()),
            s.dim,
            &[
                &self.packed,
                &l["attn_q_norm.weight"],
                &l["attn_k_norm.weight"],
                &w.rope.tc,
                &w.rope.ts,
                &self.queries,
                &b.layout,
            ],
            &all,
        )?;
        let out = &l["attn_output.weight"];
        let table = !last && w.linear.table_input(out, b.n);
        let split = format!("attention_{}_sparse{suffix}", g.kv);
        let reduce = format!(
            "attention_sparse_reduce{suffix}{}",
            if table { "_table16" } else { "" }
        );
        let total = b.seq.iter().map(|s| s.rows.div_ceil(8)).sum::<usize>();
        let few = b.bound <= 16;
        let mut pager = if b.spilled() {
            Some(
                self.pager
                    .as_ref()
                    .expect("spilled lane without pager")
                    .borrow_mut(),
            )
        } else {
            None
        };
        let mut first = 0;
        let mut cursor = 0;
        while first < b.lanes() {
            let mut args = SplashAttentionParams {
                first_sequence: first as u32,
                rows: all.rows,
                trees: all.trees,
                last_rows: last as u32,
                kv: all.kv,
                ..Default::default()
            };
            let (mut slots, mut tiles, mut most) = (0, 0, 1);
            for j in first..b.lanes() {
                let seq = &b.seq[j];
                let count = seq.rows.div_ceil(8);
                let limit = pager
                    .as_ref()
                    .map_or(usize::MAX, |p| p.tiles(seq.state.through));
                let used = if last { 1 } else { (count - cursor).min(limit) };
                let start = if last { (count - 1) * 8 } else { cursor * 8 };
                let mut splits = if count == 1 {
                    let blocks = (seq.pos + seq.rows)
                        .div_ceil(4)
                        .min(seq.rows * 513)
                        .min(STRIDE);
                    let limit = blocks.div_ceil(8).min(32).max(blocks.div_ceil(48));
                    ((seq.pos + seq.rows).div_ceil(512))
                        .clamp(32, 128)
                        .min(limit)
                } else {
                    (32 / count).max(1)
                };
                if few {
                    splits = splits.min((4 * w.linear.cores / (total * s.kv * 2)).clamp(1, 128));
                }
                let end = slots + used * s.kv * splits;
                if end > SLOTS || tiles + used > args.tile_sequence.len() {
                    break;
                }
                let d = j - first;
                let mut r = all.sequence[j];
                r.committed_tokens += start as u32;
                r.row_bound -= start as u32;
                r.stage_row += start as u32;
                r.layout_row = start as u32;
                r.split_count = splits as u32;
                r.first_slot = slots as u32;
                r.first_tile = tiles as u32;
                if lists[j] != u32::MAX {
                    r.block_stride = STRIDE as u32;
                    r.block_list = lists[j] + (start / 4) as u32;
                }
                args.sequence[d] = r;
                args.tile_sequence[tiles..tiles + used].fill(d as u8);
                args.sequences += 1;
                slots = end;
                tiles += used;
                most = most.max(splits);
                if pager.is_some() {
                    cursor = if start / 8 + used < count {
                        start / 8 + used
                    } else {
                        0
                    };
                    break;
                }
            }
            ensure!(tiles > 0, "attention workspace is too small");
            let pages = if let Some(pager) = pager.as_mut() {
                pager.stage(p, b, layer, index, &mut args, tiles)?;
                &b.sliding
            } else {
                &b.pages
            };
            p.call(
                Kernel::from(split.as_str()).extra(&[pages]),
                (s.kv * 2 * most, tiles),
                256,
                &[
                    &self.queries,
                    &self.partials,
                    &self.stats,
                    &b.tree,
                    &b.layout,
                    &index.lists,
                    &index.counts,
                    &index.row_masks,
                ],
                &args,
            )?;
            p.call(
                reduce.as_str(),
                (s.kv, group * 8, tiles),
                s.dim,
                &[
                    &self.partials,
                    &self.stats,
                    &self.packed,
                    &self.hidden,
                    &w.linear.table,
                    &w.linear.sums,
                    &b.layout,
                    &index.counts,
                ],
                &args,
            )?;
            if cursor == 0 {
                first += args.sequences as usize;
            }
        }
        w.linear.one(
            p,
            if last { b.lanes() } else { b.n },
            &self.hidden,
            out,
            y,
            Epilogue::Plain,
            table,
        )
    }
}
