//! Only live activations scale with the prefill chunk. The quadratic DeltaNet
//! state has one slot in ordinary decode or a small rollback ring for verification.
use super::{gpu::Gpu, VOCAB};
use crate::Buffer;
use anyhow::Result;

// The attention merge reads at most 128 temporary rows at a time; later
// in a layer, routed expert results can reuse the same storage.
pub(super) const ATTN_ROWS: usize = 128;
pub(super) const INDEX_ROWS: usize = 256;
pub(super) use bq_dflash::SLOTS;
// A linear history verification keeps the initial state plus the last seven
// rows. For an early rejection, replay only the first eight DeltaNet inputs.
pub(super) use bq_dflash::HISTORY_ROWS;
pub(super) const DELTA: usize = 32 * 128 * 128;
pub(super) const KV: usize = 1152;
// One correction per head and group of eight state rows. The second
// matrix is the state just before the last incomplete triangular solve.
// During decoding that space is free for the (much smaller) pending tape.
pub(super) const BLOCK: usize = 16;
// At most two rows per expert on average, the GGUF column kernel's
// capacity: 256 experts, 8 routes per token. Larger prompts keep one
// accumulation order regardless of an expert crossing this boundary.
pub(super) const SHORT_PROMPT: usize = 2 * 256 / 8;
pub(super) fn prompt_tail(pos: usize) -> usize {
    if pos <= SHORT_PROMPT {
        pos
    } else {
        pos % BLOCK
    }
}
pub(super) const MATRIX: usize = DELTA + 32 * 16;
#[derive(Default, Clone, Copy)]
pub(super) struct TiledDelta {
    pub pending: u32,
    pub prompt: bool,
    pub tail: usize,
}
pub(super) struct State {
    pub slots: usize,
    pub delta_offset: usize,
    // Packed Qwen4 keeps a single committed matrix per layer. A bit names
    // an accepted row on its update tape, excluding the committed anchor.
    pub tiled: Option<TiledDelta>,
    pub delta: Vec<Buffer>,
    pub conv: Vec<Buffer>,
    pub kv: Vec<Buffer>,
    pub ple: Buffer,
    pub draft: Vec<Buffer>,
    pub kv_bytes: usize,
    rows: usize,
    capacity: usize,
}
impl State {
    pub fn new(
        g: &Gpu,
        capacity: usize,
        speculative: bool,
        format: super::KvFormat,
    ) -> Result<Self> {
        // Each verified batch consumes at least its confirmed anchor. At
        // width eight the final row can overwrite the pre-anchor slot:
        // parents always precede their children and none precedes the root.
        let slots = if speculative { SLOTS } else { 1 };
        let buffers = |n, len| (0..n).map(|_| g.floats(len)).collect::<Result<_>>();
        let rows = capacity.min(2048);
        let kv_bytes = format.bytes();
        Ok(Self {
            slots,
            delta_offset: 0,
            tiled: g.qwen_tiles().then(TiledDelta::default),
            delta: buffers(
                30,
                if g.qwen_tiles() {
                    2 * MATRIX
                } else {
                    slots * DELTA
                },
            )?,
            conv: buffers(30, super::CONV_RING * 8192)?,
            kv: buffers(10, rows * KV * kv_bytes / 4)?,
            ple: g.floats(super::CONV_RING * 8192)?,
            draft: buffers(
                if speculative { 5 } else { 0 },
                super::DRAFT_RING * 512 * kv_bytes / 4,
            )?,
            rows,
            kv_bytes,
            capacity,
        })
    }
    // Reserve budget for the final KV allocation, plus one layer in flight.
    pub fn growth_bytes(&self) -> usize {
        let extra = self.capacity - self.rows;
        (extra * self.kv.len() + if extra > 0 { self.capacity } else { 0 }) * KV * self.kv_bytes
    }
    // Grow in geometric pages. Only one layer's old and new allocations
    // coexist at a time, and a short request never allocates the 128K limit.
    pub fn reserve(&mut self, g: &Gpu, need: usize, live: usize) -> Result<()> {
        anyhow::ensure!(
            need <= self.capacity && live <= self.rows,
            "invalid KV cursor"
        );
        if need <= self.rows {
            return Ok(());
        }
        let page = need.next_power_of_two();
        // Don't copy an entire 128K prefix a second time just for the completion.
        let rows = if page + page / 8 >= self.capacity {
            self.capacity
        } else {
            page
        };
        let stride = KV * self.kv_bytes;
        for kv in &mut self.kv {
            let next = g.metal.allocate(rows * stride)?;
            super::gpu::copy(kv, &next, live * stride);
            *kv = next;
        }
        self.rows = rows;
        Ok(())
    }
}

pub(super) struct Rotary {
    pub target: Buffer,
    pub draft: Buffer,
    pub table: Buffer,
}

pub(super) struct Work {
    pub hidden: Buffer,
    pub ple: Buffer,
    pub taps: Buffer,
    pub norm: Buffer,
    pub low: Buffer,
    pub active: Buffer,
    pub inject: Buffer,
    pub mixed: Buffer,
    pub qkvz: Buffer,
    pub ba: Buffer,
    pub context: Buffer,
    pub output: Buffer,
    pub key: Buffer,
    pub value: Buffer,
    pub index_k: Buffer,
    pub query: Buffer,
    pub rotary: Option<Rotary>,
    pub scratch: Buffer,
    pub selected: Buffer,
    pub route_groups: Buffer,
    pub route_sizes: Buffer,
    pub experts: Buffer,
    pub weights: Buffer,
    pub gate: Buffer,
    pub up: Buffer,
    pub gated: Buffer,
    pub shared: Buffer,
    pub shared_weight: Buffer,
    pub delta_inputs: Option<Buffer>,
    pub top: Buffer,
    pub rank: [Buffer; 2],
    pub dynamic: Buffer,
}
impl Work {
    // The vocabulary projection follows the last MoE / attention read.
    // Draft transitions may reuse these bytes only after ranking; target
    // injection never touches them, including during CPU sampling replay.
    pub fn logits(&self) -> &Buffer {
        &self.scratch
    }

    pub fn new(g: &Gpu, capacity: usize) -> Result<Self> {
        let batch = g.qwen_batch();
        let buf = |width| g.floats(batch * width);
        let act = |width| g.floats(batch * width * g.activations.bytes() / 4);
        let blocks = capacity.div_ceil(4);
        // Reuse these shared allocations in disjoint phases. The encoder
        // is serial. No reader is live after its phase. In particular:
        //   norm -> attention query -> gated FFN;
        //   HC up -> key -> attention context -> FFN up -> shared result;
        //   QKV and gates never coexist; values precede output projection.
        // PLE uses norm, up, qkvz and output together: keep those distinct.
        let norm = buf(8192)?;
        let up = buf(8192)?;
        let qkvz = buf(12288)?;
        let output = buf(2048)?;
        Ok(Self {
            hidden: buf(8192)?,
            ple: buf(2048)?,
            taps: act(10240)?,
            norm: norm.clone(),
            low: buf(260)?,
            active: buf(256)?,
            inject: buf(4)?,
            mixed: act(2048)?,
            qkvz: qkvz.clone(),
            ba: buf(64)?,
            context: up.clone(),
            output: output.clone(),
            key: up.clone(),
            value: output,
            index_k: buf(128)?,
            query: norm.clone(),
            rotary: if g.qwen_tiles() {
                // The reference rounds each power to FP32 before taking its reciprocal.
                let freq: [f32; 64] =
                    std::array::from_fn(|i| 1.0 / 10_000_000_f64.powf(i as f64 / 64.) as f32);
                let target: [f32; 32] = std::array::from_fn(|i| freq[i * 2]);
                Some(Rotary {
                    target: g.metal.upload(&target)?,
                    draft: g.metal.upload(&freq)?,
                    table: buf(128)?,
                })
            } else {
                None
            },
            scratch: g.floats(
                (ATTN_ROWS * 16 * 17 * 258)
                    .max(batch * 8 * 2048)
                    .max(HISTORY_ROWS * VOCAB)
                    .max(INDEX_ROWS * blocks),
            )?,
            // At most 4 * 513 entries and the count per four-row list.
            selected: buf(if g.qwen_tiles() { 528 } else { 512 })?,
            // A group contains at most 32 assignments, padded once per expert.
            route_groups: g.floats(batch * 8 + 256 * 31)?,
            route_sizes: g.floats(8)?,
            experts: buf(8)?,
            weights: buf(8)?,
            gate: qkvz,
            up: up.clone(),
            gated: norm,
            shared: up,
            shared_weight: buf(1)?,
            // The tiled history path verifies at most eight rows at once.
            delta_inputs: (!g.qwen_tiles())
                .then(|| g.floats(30 * SLOTS * (8192 + 64)))
                .transpose()?,
            rank: [
                g.floats(8 * VOCAB.div_ceil(256) * 16 * 2)?,
                g.floats(8 * VOCAB.div_ceil(256) * 16 * 2)?,
            ],
            top: g.floats(8 * 16 * 2)?,
            dynamic: buf(512)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::{
        gpu::{get, put},
        tree::Paths,
        KvFormat,
    };

    #[test]
    fn rotated_delta_ring_matches_a_single_slot_across_wrap_and_branches() -> Result<()> {
        let g = Gpu::new(KvFormat::Fp32)?;
        let mut state = State {
            slots: 8,
            delta_offset: 0,
            tiled: None,
            delta: vec![g.floats(8 * DELTA)?],
            conv: vec![],
            kv: vec![],
            ple: g.floats(super::super::CONV_RING * 8192)?,
            draft: vec![],
            kv_bytes: 4,
            rows: 0,
            capacity: 0,
        };
        let serial = g.floats(DELTA)?;
        let output = g.floats(4096 * 8)?;
        let qkv = g.floats(8192 * 8)?;
        let ba = g.floats(64 * 8)?;
        let a = g.metal.upload(&[-0.3f32; 32])?;
        let bias = g.metal.upload(&[0.13f32; 32])?;
        let values = (0..8 * 8192)
            .map(|i| ((i * 457 + i / 17) % 251) as f32 / 2048. - 0.06)
            .collect::<Vec<_>>();
        let rates = (0..8 * 64)
            .map(|i| ((i * 23 + i / 41) % 31) as f32 / 10. - 1.5)
            .collect::<Vec<_>>();
        let parents = [0, 0, 1, 0, 3, 2, 4, 3];
        let mut pos = 0;
        for path in [
            &[0, 3, 4, 6][..],
            &[0, 3, 7],
            &[0, 1, 2, 5],
            &[0],
            &[0, 3, 7],
        ] {
            put(&qkv, 0, &values);
            put(&ba, 0, &rates);
            g.execute_paths(8, &Paths::new(&parents), super::super::Phase::Decode, |p| {
                p.dispatch(
                    "delta",
                    1024,
                    1,
                    &[&qkv, &ba, &a, &bias, &state.delta[0], &output],
                    &[pos as u32, 8, 8, 1, state.delta_offset as u32],
                );
            })?;
            let mut batch = vec![0.; 8 * 4096];
            get(&output, 0, &mut batch);
            state.commit(pos, path);
            for &i in path {
                put(&qkv, 0, &values[i * 8192..(i + 1) * 8192]);
                put(&ba, 0, &rates[i * 64..(i + 1) * 64]);
                g.execute(1, |p| {
                    p.dispatch(
                        "delta",
                        1024,
                        1,
                        &[&qkv, &ba, &a, &bias, &serial, &output],
                        &[pos as u32, 1, 1, 0, 0],
                    )
                })?;
                let mut row = [0.; 4096];
                get(&output, 0, &mut row);
                assert!(row.iter().all(|x| x.is_finite()) && row.iter().any(|&x| x != 0.));
                assert_eq!(row, batch[i * 4096..(i + 1) * 4096], "pos={pos} row={i}");
                pos += 1;
            }
            let mut live = vec![0.; DELTA];
            let mut reference = vec![0.; DELTA];
            get(
                &state.delta[0],
                (pos + state.delta_offset) % state.slots * DELTA,
                &mut live,
            );
            get(&serial, 0, &mut reference);
            assert_eq!(live, reference, "committed cursor at {pos}");
        }
        Ok(())
    }
    #[test]
    fn wide_chain_replays_each_early_rejection_and_retains_every_late_state() -> Result<()> {
        let g = Gpu::new(KvFormat::Bf16)?;
        let n = HISTORY_ROWS;
        let data: Vec<_> = (0..n * 8192)
            .map(|i| ((i * 23 + i / 53) % 191) as f32 / 2048. - 0.04)
            .collect();
        let rates: Vec<_> = (0..n * 64)
            .map(|i| ((i * 37 + i / 23) % 257) as f32 / 83. - 1.)
            .collect();
        let qkv = g.metal.upload(&data)?;
        let ba = g.metal.upload(&rates)?;
        let ring = g.floats(SLOTS * DELTA)?;
        let serial = g.floats(DELTA)?;
        let y = g.floats(4096 * n)?;
        let y_ref = g.floats(4096 * n)?;
        let saved = g.floats(30 * SLOTS * 8256)?;
        let a = g.metal.upload(&[-0.3f32; 32])?;
        let bias = g.metal.upload(&[0.13f32; 32])?;
        let initial: Vec<_> = (0..DELTA).map(|i| (i % 89) as f32 / 333. - 0.1).collect();
        let mut expected = vec![0.; DELTA];
        let mut result = vec![0.; DELTA];
        let pos = 2051usize;
        let rotation = 3;
        let slot = (pos + rotation) % SLOTS;
        let layer = 29;
        // Replays through slot eight consume the original cursor. Start
        // each case from the same nonzero, wrapped state.
        for count in 1..=n {
            put(&ring, slot * DELTA, &initial);
            put(&serial, 0, &initial);
            g.execute(n, |p| {
                p.dispatch(
                    "remember_delta",
                    256,
                    SLOTS,
                    &[&qkv, &ba, &saved],
                    &[layer, SLOTS as u32],
                );
                p.dispatch(
                    "delta",
                    1024,
                    1,
                    &[&qkv, &ba, &a, &bias, &ring, &y],
                    &[pos as u32, SLOTS as u32, n as u32, 1, rotation as u32],
                );
                p.dispatch(
                    "delta",
                    1024,
                    1,
                    &[&qkv, &ba, &a, &bias, &serial, &y_ref],
                    &[pos as u32, 1, count as u32, 0, 0],
                );
            })?;
            get(&ring, slot * DELTA, &mut result);
            assert!(initial == result, "overwrote the original state");
            let mut actual_row = [0.; 4096];
            let mut expected_row = [0.; 4096];
            get(&y, (count - 1) * 4096, &mut actual_row);
            get(&y_ref, (count - 1) * 4096, &mut expected_row);
            assert_eq!(actual_row, expected_row, "row {count}");
            if count <= SLOTS {
                g.execute(count, |p| {
                    p.dispatch(
                        "delta",
                        1024,
                        1,
                        &[&saved, &saved, &a, &bias, &ring, &y],
                        &[
                            pos as u32,
                            SLOTS as u32,
                            count as u32,
                            2 + layer,
                            rotation as u32,
                        ],
                    )
                })?;
            }
            get(&ring, (slot + count) % SLOTS * DELTA, &mut result);
            get(&serial, 0, &mut expected);
            assert!(
                result == expected,
                "incorrect state for a {count}-token commit"
            );
        }
        Ok(())
    }
}
