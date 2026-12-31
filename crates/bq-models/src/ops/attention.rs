// SPDX-License-Identifier: Apache-2.0
// Scheduling model derived from Splash 1.9.3 ops/AttentionPlanning.
//! Each lane describes its own prefix length. The planner balances partial
//! reductions across all visible pages while preserving the shader's tiles.
use crate::{
    abi::*,
    state::{Batch, PAGE},
};

pub(super) fn rows(b: &Batch<'_>, layer: usize) -> SplashAttentionParams {
    let mut a = SplashAttentionParams {
        sequences: b.lanes() as u32,
        rows: b.n as u32,
        trees: b.decode as u32,
        kv: b.geom().kv_layer(layer),
        ..Default::default()
    };
    let mut staged = 0;
    for (entry, lane) in a.sequence.iter_mut().zip(&b.seq) {
        let stride = lane.rows.next_multiple_of(PAGE);
        *entry = SplashAttentionSequence {
            committed_tokens: lane.pos as u32,
            row_bound: lane.rows as u32,
            stage_row: staged as u32,
            chunk_stride: stride as u32,
            page_table_entries: (lane.pos + lane.rows).div_ceil(PAGE) as u32,
            ..Default::default()
        };
        staged += stride * b.geom().model.kv;
    }
    a
}

pub(super) struct Cost {
    pub resident: usize,
    pub split: usize,
    pub page: usize,
    pub core_page: usize,
    pub combine: usize,
    pub reduce: usize,
}

impl Cost {
    pub fn relative(quads: bool) -> Self {
        if quads {
            Self {
                resident: 9,
                split: 24000,
                page: 1500,
                core_page: 800,
                combine: 300,
                reduce: 1000,
            }
        } else {
            Self {
                resident: 9,
                split: 8000,
                page: 3000,
                core_page: 400,
                combine: 1500,
                reduce: 2000,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn splits(
        &self,
        cores: usize,
        dim: usize,
        combined: usize,
        pages: usize,
        work: usize,
        fewest: usize,
        most: usize,
    ) -> usize {
        let resident = (self.resident * 256 / dim * cores / 4).max(1);
        let parts = work.div_ceil(pages);
        let wave = |live: usize, per: usize| {
            let others = live.div_ceil(cores) - 1;
            self.split + per * (self.page + others * self.core_page * dim / 256)
        };
        let mut best = fewest.min(most);
        let mut least = usize::MAX;
        for splits in fewest.min(most)..=most.min(pages) {
            let per = pages.div_ceil(splits);
            if pages.div_ceil(per) != splits {
                continue;
            }
            let groups = parts * splits;
            let rest = groups % resident;
            let ns = groups / resident * wave(resident, per)
                + if rest > 0 { wave(rest, per) } else { 0 }
                + if splits > 1 {
                    (self.reduce + splits * self.combine) * parts / combined
                } else {
                    0
                };
            if ns < least {
                least = ns;
                best = splits;
            }
        }
        best
    }
}
