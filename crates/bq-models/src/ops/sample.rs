// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 ops/Sampling.
//! Sampling noise depends only on the seed and absolute token position.
//! Sharing the noise with the draft preserves the target distribution.
use crate::{
    abi::*,
    descriptor::Layout,
    gpu::{Buf, Compute, Gpu},
    state::{Batch, Storage, VERIFY},
    Job,
};
use anyhow::{ensure, Result};

const SHARDS: usize = 16;
const STEP: u64 = 0x9e3779b97f4a7c15;
const NONE: u32 = u32::MAX;

pub(crate) struct Cutoff<'a> {
    pub row: usize,
    pub end: &'a [u32],
    pub waits: bool,
}

pub(crate) struct Policy<'a> {
    pub job: &'a Job,
    pub position: usize,
    pub remaining: usize,
    pub penalties: Option<&'a [u32]>,
    pub masks: Option<&'a [u32]>,
    pub strict: bool,
    pub close: u32,
    pub also_ends: u32,
    pub cutoff: Option<Cutoff<'a>>,
    pub exclusion: Option<(u32, &'a [u32], u32)>,
}

impl Policy<'_> {
    pub fn noise(&self) -> u64 {
        self.job
            .seed
            .wrapping_add((self.position as u64).wrapping_mul(STEP))
    }
    pub fn samples(&self) -> bool {
        self.job.temperature > 0. && self.job.min_p < 1. && self.job.top_k != 1
    }
}

pub(crate) struct Sampler {
    vocabulary: usize,
    stops: [u32; 4],
    masks: Buf,
    penalties: Buf,
    cutoff: Buf,
    mass: Buf,
    records: Buf,
    values: Buf,
    indices: Buf,
    pub selected: Buf,
    pub retained: Buf,
    pub accepted: Buf,
}
impl Sampler {
    pub fn new(gpu: &Gpu, s: Layout, lanes: usize) -> Result<Self> {
        let mut stops = [NONE; 4];
        stops[..s.stops().len()].copy_from_slice(s.stops());
        let n = lanes * VERIFY;
        Ok(Self {
            vocabulary: s.vocab,
            stops,
            masks: gpu.alloc(lanes * (VERIFY + 1) * s.vocab.div_ceil(32) * 4)?,
            penalties: gpu.alloc(lanes * s.vocab * 4)?,
            cutoff: gpu.alloc(n * 4)?,
            mass: gpu.alloc(n * SHARDS * size_of::<TargetShardMass>())?,
            records: gpu.alloc(n * size_of::<TargetVocabularyRow>())?,
            values: gpu.alloc(n * SHARDS * 4)?,
            indices: gpu.alloc(n * SHARDS * 4)?,
            selected: gpu.alloc(n * 4)?,
            retained: gpu.alloc(lanes * 4)?,
            accepted: gpu.alloc(lanes * 4)?,
        })
    }

    pub fn first(
        &self,
        p: &mut Compute<'_>,
        store: &Storage,
        logits: &Buf,
        policies: &[Policy<'_>],
    ) -> Result<()> {
        let mut rows = SampleFirstRowsParams::default();
        for (i, row) in rows.row[..policies.len()].iter_mut().enumerate() {
            *row = i as u32;
        }
        p.call(
            "decode_sample_first_rows",
            policies.len(),
            1,
            &[&store.layout, &store.tree],
            &rows,
        )?;
        self.sample(p, store, logits, policies, 1, false)
    }

    pub fn verify(
        &self,
        p: &mut Compute<'_>,
        store: &Storage,
        logits: &Buf,
        b: &Batch<'_>,
        policies: &[Policy<'_>],
    ) -> Result<()> {
        self.sample(p, store, logits, policies, b.bound, true)?;
        let mut args = AcceptBatchParams {
            stop_tokens: self.stops,
            ..Default::default()
        };
        for (i, policy) in policies.iter().enumerate() {
            args.remaining[i] = policy.remaining.clamp(1, b.bound) as u32;
            args.thinking_close[i] = policy.close;
            args.thinking_also_ends[i] = policy.also_ends;
        }
        p.call(
            "decode_accept_tree",
            b.lanes(),
            1,
            &[
                &b.ids,
                &b.tree,
                &self.selected,
                &self.retained,
                &self.accepted,
                &b.paths,
                &b.layout,
            ],
            &args,
        )
    }

    fn sample(
        &self,
        p: &mut Compute<'_>,
        store: &Storage,
        logits: &Buf,
        policies: &[Policy<'_>],
        cap: usize,
        decode: bool,
    ) -> Result<()> {
        let lanes = policies.len();
        let v = self.vocabulary;
        let words = v.div_ceil(32);
        let vocabulary = v as u32;
        let mask_row = decode as u32;
        let mut args = TargetSamplingParams {
            vocabulary,
            mask_row,
            mask_words: words as u32,
            stop_tokens: self.stops,
            ..Default::default()
        };
        let mut penalties = SamplingPenaltyParams {
            vocabulary,
            ..Default::default()
        };
        let mut cut = ThinkingCutoffParams {
            vocabulary,
            mask_row,
            mask_words: words as u32,
            ..Default::default()
        };
        let mut exclude = ExcludedTokenParams {
            vocabulary,
            token: [NONE; 64],
            ..Default::default()
        };
        let (mut sampled, mut cuts, mut excludes) = (false, false, false);
        for (i, policy) in policies.iter().enumerate() {
            let j = policy.job;
            if policy.samples() {
                let noise = policy.noise();
                args.top_k[i] = if j.top_k == 0 {
                    vocabulary
                } else {
                    vocabulary.min(j.top_k)
                };
                args.top_p[i] = j.top_p;
                args.temperature[i] = j.temperature;
                args.min_p[i] = j.min_p;
                args.noise[i] = [noise as u32, (noise >> 32) as u32];
                args.flags[i] |= 1;
                sampled = true;
            }
            if let Some(masks) = policy.masks {
                ensure!(
                    masks.len() <= words * cap && masks.len().is_multiple_of(words),
                    "invalid constraint mask"
                );
                self.masks
                    .write_at((i * (VERIFY + 1) + mask_row as usize) * words * 4, masks);
                args.flags[i] |= 2;
            }
            if j.ignore_eos || policy.strict {
                args.flags[i] |= 4;
            }
            if let Some(counts) = policy.penalties {
                let k = penalties.entries as usize;
                penalties.entries += 1;
                penalties.lane[k] = i as u32;
                penalties.table_row[k] = i as u32;
                penalties.repetition[k] = j.repetition;
                penalties.repetition_inverse[k] = (1. / j.repetition).min(f32::MAX);
                penalties.presence[k] = j.presence;
                penalties.frequency[k] = j.frequency;
                ensure!(counts.len() == v, "invalid penalty vocabulary");
                self.penalties.write_at(i * v * 4, counts);
            }
            cut.row[i] = cap as u32;
            if let Some(cutoff) = policy.cutoff.as_ref().filter(|c| c.row < cap) {
                let n = cutoff.end.len().min(cap - cutoff.row);
                ensure!(n > 0, "empty thinking cutoff");
                cut.row[i] = cutoff.row as u32;
                cut.waits[i] = cutoff.waits as u32;
                cut.count[i] = n as u32;
                cut.close[i] = *cutoff.end.last().unwrap();
                cut.also_ends[i] = policy.also_ends;
                self.cutoff.write_at(i * VERIFY * 4, &cutoff.end[..n]);
                cuts = true;
            }
            if let Some((token, after, read)) = policy.exclusion {
                ensure!(after.len() <= 6, "invalid exclusion prefix");
                exclude.token[i] = token;
                exclude.length[i] = after.len() as u32;
                exclude.after[i][..after.len()].copy_from_slice(after);
                exclude.read[i] = read | 1;
                excludes = true;
            }
        }
        let (layout, tree, ids) = (&store.layout, &store.tree, &store.ids);
        if penalties.entries != 0 {
            p.call(
                "decode_sample_penalize",
                (v.div_ceil(256), penalties.entries as usize),
                256,
                &[logits, &self.penalties, ids, tree, layout],
                &penalties,
            )?;
        }
        if excludes {
            p.call(
                "decode_sample_exclude",
                lanes,
                1,
                &[logits, layout, ids, tree],
                &exclude,
            )?;
        }
        if sampled {
            p.call(
                "decode_sample_mass_sharded",
                (cap * SHARDS, lanes),
                256,
                &[logits, &self.masks, &self.mass, layout, layout],
                &args,
            )?;
            p.call(
                "decode_sample_vocabulary_search",
                (cap, lanes),
                1024,
                &[
                    logits,
                    &self.masks,
                    &self.mass,
                    &self.records,
                    layout,
                    layout,
                ],
                &args,
            )?;
        }
        p.call(
            "decode_sample_argmax_sharded",
            (cap * SHARDS, lanes),
            256,
            &[
                logits,
                &self.masks,
                &self.records,
                &self.values,
                &self.indices,
                layout,
                tree,
            ],
            &args,
        )?;
        p.call(
            "decode_sample_argmax_reduce",
            (cap, lanes),
            32,
            &[&self.values, &self.indices, &self.selected, layout],
            &(),
        )?;
        if cuts {
            p.call(
                "decode_sample_thinking_cutoff",
                lanes,
                1,
                &[ids, &self.masks, tree, &self.selected, layout, &self.cutoff],
                &cut,
            )?;
        }
        Ok(())
    }
}
