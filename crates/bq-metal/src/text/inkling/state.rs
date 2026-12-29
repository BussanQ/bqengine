use super::{gpu, Buffer, Gpu, KvFormat, BATCH, DRAFT_RING, H, PADDED, VOCAB};
use anyhow::Result;

pub(super) const CONV_RING: usize = 16;
pub(super) const CONV_WIDTH: usize = 2 * 1024 + 2 * H;

pub(super) struct Visit {
    pub kv: Buffer,
    pub conv: Buffer,
    pub capacity: usize,
}
/// Slots belong to *visits*, not physical layers: two passes over the same
/// weights must never read one another's K, V or previous convolution taps.
pub(super) struct State {
    pub visits: Vec<Visit>,
    pub draft: Vec<Buffer>,
    pub stride: usize,
}
impl State {
    pub fn new(g: &Gpu, capacity: usize, kv: KvFormat, draft: bool) -> Result<Self> {
        let stride = 2048 * kv.bytes();
        let mut visits = Vec::with_capacity(48);
        for visit in 0..48 {
            let rows = if visit % 6 == 5 {
                capacity
            } else {
                capacity.min(1024 + BATCH)
            };
            visits.push(Visit {
                kv: g.metal.allocate(rows * stride)?,
                conv: g.floats(CONV_RING * CONV_WIDTH)?,
                capacity: rows,
            });
        }
        let draft = (0..if draft { 5 } else { 0 })
            .map(|_| g.metal.allocate(DRAFT_RING * stride))
            .collect::<Result<_>>()?;
        Ok(Self {
            visits,
            draft,
            stride,
        })
    }
    // A forward-only physical path makes each move safe even at ring wrap.
    // Nothing outside the accepted prefix can subsequently be read.
    pub fn commit(&mut self, pos: usize, path: &[usize]) {
        for (depth, &physical) in path.iter().enumerate() {
            if depth == physical {
                continue;
            }
            let (from, to) = (pos + physical, pos + depth);
            for v in &self.visits {
                gpu::slide(&v.kv, from % v.capacity, to % v.capacity, self.stride);
                gpu::slide(&v.conv, from % CONV_RING, to % CONV_RING, CONV_WIDTH * 4);
            }
            for cache in &self.draft {
                gpu::slide(cache, from % DRAFT_RING, to % DRAFT_RING, self.stride);
            }
        }
    }
}

pub(in crate::text) struct Work {
    pub hidden: Buffer,
    pub bank: Buffer,
    pub prelude: Buffer,
    pub mix: Buffer,
    pub message: Buffer,
    pub adjusted: Buffer,
    pub control: Buffer,
    pub low: Buffer,
    pub norm: [Buffer; 3],
    pub q: Buffer,
    pub k: Buffer,
    pub v: Buffer,
    pub kd: Buffer,
    pub vd: Buffer,
    pub rel: Buffer,
    pub gate: Buffer,
    pub sink: Buffer,
    pub context: Buffer,
    pub output: Buffer,
    pub ids: Buffer,
    pub weights: Buffer,
    pub groups: Buffer,
    pub dispatch: Buffer,
    pub pair: Buffer,
    pub gated: Buffer,
    pub expert_out: Buffer,
    pub draft_up: Buffer,
    pub taps: Buffer,
    pub dynamic: Buffer,
    pub draft_q: Buffer,
    pub select: Buffer,
    pub projected: Buffer,
    pub logits: Buffer,
    pub rank: [Buffer; 2],
    pub top: Buffer,
}
impl Work {
    pub fn new(g: &Gpu) -> Result<Self> {
        let f = |d| g.floats(BATCH * d);
        let act = |d| g.metal.allocate(BATCH * d * g.activations.bytes());
        let rank = || g.floats(8 * VOCAB.div_ceil(256) * 16 * 2);
        // The two 2304-wide routed projections never overlap in time.
        // Draft noise reuses these same buffers only after the target pass.
        let pair = f(8 * H)?;
        Ok(Self {
            hidden: f(H)?,
            bank: f(7 * H)?,
            prelude: f(H)?,
            mix: f(H)?,
            message: f(H)?,
            adjusted: f(H)?,
            control: act(2 * H)?,
            low: f(64)?,
            norm: [act(H)?, act(H)?, act(H)?],
            q: f(4096)?,
            k: f(1024)?,
            v: f(1024)?,
            kd: f(32)?,
            vd: f(32)?,
            rel: f(384)?,
            gate: f(3072)?,
            sink: f(24)?,
            context: act(4096)?,
            output: f(H)?,
            ids: f(8)?,
            weights: f(8)?,
            groups: g.floats(BATCH * 8 + 128 * 31)?,
            dispatch: g.floats(8)?,
            pair: pair.clone(),
            gated: act(8 * 1152)?,
            expert_out: pair,
            draft_up: g.floats(8 * 6912)?,
            taps: act(4 * H)?,
            dynamic: g.floats(8 * 576)?,
            draft_q: g.floats(8 * 4096)?,
            select: g.floats(8 * 256)?,
            projected: g.floats(8 * PADDED)?,
            logits: g.floats(8 * VOCAB)?,
            rank: [rank()?, rank()?],
            top: g.floats(8 * 16 * 2)?,
        })
    }
}
