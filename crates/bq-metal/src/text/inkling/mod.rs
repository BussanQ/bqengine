//! Inkling-2-Mini UD-IQ1_S. The token cursor, convolution rings and KV are
//! private to this request. No model code outside the Rust/Metal runtime.
mod checkpoint;
mod draft;
mod layer;
mod selector;
mod state;
use super::{
    gpu::{self, Gpu, Linear, Load, Pass},
    sampling::Sampling,
    tree::Paths,
    Activations, CacheReport, KvFormat, Phase, Prediction, Verification, VerifyRows, DRAFT_RING,
    MAX_CONTEXT,
};
use crate::Buffer;
use anyhow::{ensure, Context, Result};
use bq_formats::{DFlash2, DraftTarget, Gguf, Weights};
use bq_tensor::{Kind, Matrix};
use draft::Draft;
use layer::Layer;
use state::State;
pub(super) use state::Work;

const H: usize = 2304;
pub(super) const VOCAB: usize = 200058;
const PADDED: usize = 201024;
const BATCH: usize = 512;
// One complete draft context window fits in a single prefill pass.
pub(super) const TILE_BATCH: usize = super::DRAFT_WINDOW;
// Largest gather and gate/up tile in kernels/inkling/splash/experts.metal.
pub(super) const EXPERT_TILE_ROWS: usize = 48;

impl Gpu {
    pub(in crate::text) fn inkling_batch(&self) -> usize {
        if self.inkling_tiles() {
            TILE_BATCH
        } else {
            BATCH
        }
    }
}

pub(super) const SOURCE: &str = concat!(
    include_str!("../../../../../kernels/inkling/quant.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/block.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/attention.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/draft.metal")
);
pub(super) const FUNCTIONS: &[&str] = &[
    "ink_dense8",
    "ink_dense32",
    "ink_pack_vocab",
    "ink_vocab",
    "ink_bf8",
    "ink_qkvg",
    "ink_tile16",
    "ink_tile17",
    "ink_tile19",
    "ink_tile22",
    "ink_tile40",
    "ink_tile42",
    "ink_row16",
    "ink_row17",
    "ink_row19",
    "ink_row22",
    "ink_row40",
    "ink_row42",
    "ink_embed",
    "ink_norm",
    "ink_store",
    "ink_prelude",
    "ink_reset",
    "ink_mix",
    "ink_ctrl_input",
    "ink_control",
    "ink_route",
    "ink_situ",
    "ink_combine",
    "ink_save",
    "ink_residual",
    "ink_tap",
    "ink_last_tap",
    "ink_logits",
    "ink_kv",
    "ink_q",
    "ink_attention",
    "ink_noise_attention",
    "ink_draft_kv",
    "ink_draft_q",
    "ink_draft_input",
    "ink_draft_out",
    "ink_glu",
];

fn validate(h: &Gguf) -> Result<()> {
    ensure!(
        h.architecture.as_deref() == Some("inkling2_loop"),
        "expected inkling2_loop GGUF"
    );
    for (name, val) in [
        ("block_count", 24),
        ("embedding_length", 2304),
        ("expert_count", 128),
        ("expert_used_count", 8),
        ("expert_feed_forward_length", 1152),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("attention.key_length_swa", 128),
        ("attention.value_length_swa", 128),
        ("attention.sliding_window", 1024),
        ("attention.relative_length", 16),
        ("attention.relative_extent", 1024),
        ("attention.log_scale_floor", 8192),
        ("shortconv.l_cache", 4),
        ("attn_res.block_size", 6),
        ("loop.count", 3),
        ("loop.start", 6),
        ("loop.end", 18),
        ("loop.gate_rank", 64),
        ("vocab_size", 201024),
        ("vocab_size_unpadded", 200058),
    ] {
        ensure!(
            h.integer(&format!("inkling2_loop.{name}"))? == val,
            "unsupported Inkling {name}"
        );
    }
    for (name, val) in [
        ("attention.layer_norm_rms_epsilon", 1e-6),
        ("attention.qk_clip", 512f32.sqrt()),
        ("attention.relative_clip", 8.),
        ("attention.log_scale_alpha", 0.1),
        ("activation.situ_beta", 4.),
        ("activation.situ_linear_beta", 25.),
        ("expert_weights_scale", 8.),
        ("final_logit_softcapping", 30.),
    ] {
        ensure!(
            h.real(&format!("inkling2_loop.{name}"))? == val,
            "unsupported Inkling {name}"
        );
    }
    let local = h.integers("inkling2_loop.attention.sliding_window_pattern")?;
    ensure!(
        local.len() == 24
            && local
                .iter()
                .enumerate()
                .all(|(i, &x)| x == u64::from(i % 6 != 5))
            && h.integers("inkling2_loop.attention.head_count")? == [24; 24]
            && h.integers("inkling2_loop.attention.head_count_kv")? == [8; 24],
        "unsupported Inkling attention layout"
    );
    ensure!(
        !h.has("inkling2_loop.loop.varying") || h.integer("inkling2_loop.loop.varying")? == 0,
        "expected fixed Inkling loop"
    );
    Ok(())
}

fn physical(visit: usize) -> usize {
    match visit {
        0..6 => visit,
        6..42 => 6 + (visit - 6) % 12,
        _ => visit - 24,
    }
}

fn project_logits(p: &Pass<'_>, b: &Work, head: &Linear, n: usize, proposal: bool) {
    p.rows(head, &b.norm[0], &b.projected, p.n - n, n);
    p.dispatch(
        "ink_logits",
        VOCAB.div_ceil(32),
        n,
        &[&b.projected, &b.logits],
        &[u32::from(!proposal)],
    );
    p.rank_data(
        &b.logits,
        &b.rank,
        &b.top,
        n,
        if proposal { 16 } else { 1 },
        VOCAB,
    );
}

/// Select the Inkling projection and attention implementation. The tiled
/// implementation changes rounding and packs BF16 draft projections to AF4G64.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InklingKernels {
    /// Use tiled kernels on supported devices with BF16 activations and KV.
    #[default]
    Auto,
    /// Keep the original GGUF and BF16 draft projections.
    Standard,
    /// Require tiled kernels. Fail instead of silently falling back.
    Tiled,
}

pub struct Inkling<'a> {
    gpu: Gpu,
    emb: Matrix<'a>,
    emb_norm: Buffer,
    head: Linear,
    head_norm: Buffer,
    head_query: Buffer,
    layers: Vec<Layer>,
    state: State,
    work: Work,
    draft: Option<Draft>,
    pos: usize,
    capacity: usize,
    sampling: Sampling,
    stats: Verification,
    cache: Option<bq_cache::PrefixCache>,
    cache_step: usize,
    last_prompt: Vec<u32>,
    // Only the tiled draft selector needs confirmed IDs for suffix lookup.
    history: Vec<u32>,
    high_water: usize,
    weights: (u64, Option<u64>),
}

impl<'a> Inkling<'a> {
    pub fn uses_packed_tiles(&self) -> bool {
        self.gpu.inkling_tiles()
    }

    pub fn load(
        model: &'a Weights,
        capacity: usize,
        draft: Option<&DFlash2>,
        format: KvFormat,
        limit: Option<usize>,
        activations: Activations,
    ) -> Result<Self> {
        Self::load_with_kernels(
            model,
            capacity,
            draft,
            format,
            limit,
            activations,
            InklingKernels::Auto,
        )
    }

    pub fn load_with_kernels(
        model: &'a Weights,
        capacity: usize,
        draft: Option<&DFlash2>,
        format: KvFormat,
        limit: Option<usize>,
        activations: Activations,
        kernels: InklingKernels,
    ) -> Result<Self> {
        validate(model.header())?;
        ensure!(
            draft.is_none_or(|d| d.target() == DraftTarget::Inkling2Mini),
            "Inkling-2-Mini requires its own DFlash2 draft"
        );
        ensure!(
            (1..=MAX_CONTEXT).contains(&capacity)
                && capacity as u64 <= model.header().integer("inkling2_loop.context_length")?,
            "Inkling context out of range"
        );
        let emb = model.tensor("token_embd.weight", &[H, PADDED])?;
        ensure!(
            emb.kind() == Kind::Iq4Xs
                && model.tensor("output.weight", &[H, PADDED])?.kind() == Kind::Iq4Xs,
            "expected Inkling-2-Mini UD-IQ1_S with IQ4_XS embeddings and output"
        );
        let mut gpu = Gpu::for_model(format, activations, true)?;
        ensure!(
            gpu.metal.unified_memory(),
            "Inkling requires unified memory"
        );
        gpu.metal.allocation_limit = limit;
        let compatible = activations == Activations::Bf16
            && format == KvFormat::Bf16
            && gpu.supports_inkling_tiles();
        ensure!(
            kernels != InklingKernels::Tiled || compatible,
            "tiled Inkling kernels require BF16 activations and KV, macOS 26 and Apple9 GPU lane pairs"
        );
        if kernels != InklingKernels::Standard && compatible {
            gpu.enable_inkling_tiles()?;
        }
        let mut l = Load {
            gpu: &gpu,
            model,
            prefix: String::new(),
        };
        let emb_norm = l.norm("token_embd_norm.weight", H)?;
        let head = l.linear("output.weight", H, PADDED)?;
        let head_query = l.norm("output_res_query.weight", H)?;
        let head_norm = l.norm("output_norm.weight", H)?;
        let mut layers = Vec::with_capacity(24);
        for i in 0..24 {
            l.prefix = format!("blk.{i}.");
            layers.push(Layer::load(&l, i).with_context(|| format!("Inkling layer {i}"))?);
        }
        let weights = (model.identity(), draft.map(DFlash2::identity));
        let draft = draft.map(|f| Draft::new(&gpu, f)).transpose()?;
        let state = State::new(&gpu, capacity, format, draft.is_some())?;
        let work = Work::new(&gpu)?;
        Ok(Self {
            gpu,
            emb,
            emb_norm,
            head,
            head_norm,
            head_query,
            layers,
            state,
            work,
            draft,
            pos: 0,
            capacity,
            sampling: Default::default(),
            stats: Default::default(),
            cache: None,
            cache_step: 0,
            weights,
            last_prompt: Vec::new(),
            history: Vec::new(),
            high_water: 0,
        })
    }
    pub fn set_sampling(&mut self, temperature: f32, seed: u64) -> Result<()> {
        ensure!(
            self.cache.is_none() && self.pos == 0 && (0.0..=100.).contains(&temperature),
            "invalid Inkling sampling configuration"
        );
        self.sampling = Sampling { temperature, seed };
        Ok(())
    }
    pub fn metal_bytes(&self) -> usize {
        self.gpu.allocated()
    }
    pub fn metal_peak_bytes(&self) -> usize {
        self.gpu.metal.peak_bytes()
    }
    pub fn mapped_expert_bytes(&self) -> usize {
        self.gpu.mapped_expert_bytes.get()
    }
    pub fn verification(&self) -> Verification {
        self.stats
    }
    fn embed(&self, ids: &[u32]) -> Result<()> {
        let mut row = [0.; H];
        for (i, &id) in ids.iter().enumerate() {
            if i == 0 || ids[i - 1] != id {
                bq_ops::decode_row(self.emb, id as usize, &mut row)?;
            }
            gpu::put(&self.work.hidden, i * H, &row);
        }
        Ok(())
    }
    fn forward(
        &self,
        ids: &[u32],
        paths: &Paths,
        phase: Phase,
        outputs: usize,
        inject: bool,
    ) -> Result<Vec<Prediction>> {
        let n = ids.len();
        ensure!(
            (1..=self.gpu.inkling_batch()).contains(&n)
                && outputs <= n.min(8)
                && self.pos + n <= self.capacity,
            "invalid Inkling batch"
        );
        let b = &self.work;
        let pos = self.pos as u32;
        let draft = self.draft.as_ref().filter(|_| inject);
        let draws = self.sampling.draws(self.pos, n - outputs, outputs, paths);
        self.embed(ids)?;
        self.gpu.execute_paths(n, paths, phase, |p| {
            p.ink_embed(&b.hidden, &self.emb_norm);
            let mut blocks = 0;
            for (visit, state) in self.state.visits.iter().enumerate() {
                if visit == 6 {
                    p.run("ink_prelude", H / 32, &[&b.hidden, &b.prelude], &[]);
                }
                if visit == 18 || visit == 30 {
                    if p.uses_inkling_tiles() {
                        p.dispatch(
                            "ink_next_pass",
                            18 * n,
                            1,
                            &[&b.hidden, &b.prelude, &b.bank],
                            &[n as u32],
                        );
                    } else {
                        p.run(
                            "ink_reset",
                            1,
                            &[&b.hidden, &b.prelude, &b.bank],
                            &[n as u32],
                        );
                    }
                    blocks = 1;
                }
                // DFlash2 capture IDs name the incoming partial residual at
                // each visit, plus the final, normalized model output (48).
                if draft.is_some() {
                    if let Some(tap) = DFlash2::INKLING_VISITS.iter().position(|&v| v == visit) {
                        p.run("ink_tap", H / 32, &[&b.hidden, &b.taps], &[tap as u32]);
                    }
                }
                let layer = &self.layers[physical(visit)];
                layer.forward(p, b, state, pos, blocks, (18..42).contains(&visit));
                blocks += u32::from(layer.boundary);
            }
            if outputs > 0 || draft.is_some() {
                if p.uses_inkling_tiles() {
                    layer::mix_norm(p, b, blocks, &self.head_query, [&self.head_norm; 3], 1);
                } else {
                    p.run("ink_store", 1, &[&b.hidden, &b.bank], &[n as u32, blocks]);
                    p.run(
                        "ink_mix",
                        1,
                        &[&b.bank, &self.head_query, &b.mix],
                        &[n as u32, 0, blocks + 1, 0],
                    );
                    p.run("ink_norm", 1, &[&b.mix, &self.head_norm, &b.norm[0]], &[]);
                }
                if outputs > 0 {
                    project_logits(p, b, &self.head, outputs, false);
                    draws.encode(p, b);
                }
                if let Some(d) = draft {
                    p.run("ink_last_tap", H / 32, &[&b.norm[0], &b.taps], &[]);
                    d.inject(p, b, &self.state, pos);
                }
            }
        })?;
        draws.read(b)
    }
    fn prefill(&mut self, prompt: &[u32]) -> Result<Prediction> {
        let end = self.pos + prompt.len();
        let mut last = None;
        for chunk in prompt.chunks(self.gpu.inkling_batch()) {
            let remaining = end - self.pos - chunk.len();
            last = self
                .forward(
                    chunk,
                    &Paths::default(),
                    Phase::Prefill,
                    usize::from(remaining == 0),
                    remaining < 2048,
                )?
                .pop();
            self.pos += chunk.len();
        }
        last.context("missing Inkling prediction")
    }
    pub fn advance(
        &mut self,
        anchor: u32,
        remaining: usize,
        mode: VerifyRows,
        stop: impl Fn(u32) -> bool,
    ) -> Result<Vec<Prediction>> {
        ensure!(
            (anchor as usize) < VOCAB && remaining > 0 && remaining <= self.capacity - self.pos,
            "invalid Inkling anchor or decode budget"
        );
        let tentative = if self.draft.is_some() {
            remaining.min(8)
        } else {
            1
        };
        self.high_water = self.high_water.max(self.pos + tentative);
        let Some(draft) = self.draft.as_ref().filter(|_| remaining > 1) else {
            let step = self.forward(&[anchor], &Paths::default(), Phase::Decode, 1, true)?;
            if !self.history.is_empty() {
                self.history.push(anchor);
            }
            self.pos += 1;
            return Ok(step);
        };
        let n = remaining.min(8);
        let mut noise = [DFlash2::INKLING_MASK; 8];
        noise[0] = anchor;
        self.embed(&noise[..n])?;
        self.gpu.execute(n, |p| {
            // The draft shares Inkling's normalized embedding function.
            p.ink_embed(&self.work.hidden, &self.emb_norm);
            draft.propose(
                p,
                &self.work,
                &self.state,
                &self.head,
                self.pos as u32,
                anchor,
            );
            if p.uses_inkling_tiles() && self.sampling.temperature.is_normal() {
                let [low, high, temp] = self.sampling.noise_params();
                p.dispatch(
                    "ink_tree_noise",
                    16,
                    n - 1,
                    &[&self.work.top, &self.work.mix],
                    &[low, high, temp, self.pos as u32 + 1],
                );
            }
        })?;
        let tree = if self.gpu.inkling_tiles() {
            self.history.push(anchor);
            let result =
                draft.candidates(&self.work, n - 1, anchor, mode, &stop, Some(&self.history));
            self.history.pop();
            result?
        } else {
            draft.candidates(&self.work, n - 1, anchor, mode, &stop, None)?
        };
        let paths = Paths::new(&tree.parents);
        let truth = self.forward(&tree.ids, &paths, Phase::Decode, tree.ids.len(), true)?;
        let confirmed = tree.confirmed(&truth, stop);
        self.state.commit(self.pos, &confirmed);
        if self.gpu.inkling_tiles() {
            self.history.extend(confirmed.iter().map(|&i| tree.ids[i]));
        }
        self.pos += confirmed.len();
        self.stats.cycles += 1;
        self.stats.proposed += tree.ids.len() - 1;
        self.stats.accepted += confirmed.len() - 1;
        self.stats.trees += usize::from(paths.0[0] != 0);
        self.stats.redirects += usize::from(confirmed.last() != Some(&(confirmed.len() - 1)));
        Ok(confirmed.into_iter().map(|i| truth[i]).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn three_passes_use_shared_weights_with_distinct_cursors() {
        let visits = (0..48).map(physical).collect::<Vec<_>>();
        assert_eq!(
            visits,
            (0..6)
                .chain((6..18).cycle().take(36))
                .chain(18..24)
                .collect::<Vec<_>>()
        );
        for (i, &p) in visits.iter().enumerate() {
            assert_eq!(i % 6, p % 6);
        }
    }

    #[test]
    fn padded_logits_never_enter_ranking_or_the_final_sampling_interval() -> Result<()> {
        let g = Gpu::for_model(KvFormat::Bf16, Activations::Bf16, true)?;
        let b = Work::new(&g)?;
        // Poison every padding slot, including slots adjacent to the next row.
        let mut src = vec![f32::NAN; 2 * PADDED];
        for (row, id) in src
            .as_chunks_mut::<PADDED>()
            .0
            .iter_mut()
            .zip([VOCAB - 1, 0])
        {
            row[..VOCAB].fill(-100.);
            row[id] = 20.;
        }
        gpu::put(&b.projected, 0, &src);
        let s = Sampling {
            temperature: 0.3,
            seed: 71,
        };
        let draws = s.draws(530, 0, 2, &Paths::default());
        g.execute(2, |p| {
            p.dispatch(
                "ink_logits",
                VOCAB.div_ceil(32),
                2,
                &[&b.projected, &b.logits],
                &[1],
            );
            p.rank_data(&b.logits, &b.rank, &b.top, 2, 1, VOCAB);
            draws.encode(p, &b);
        })?;
        let predictions = draws.read(&b)?;
        assert_eq!(predictions[0].id as usize, VOCAB - 1);
        assert_eq!(predictions[1].id, 0);
        for pred in predictions {
            assert!((pred.logit - 30. * (20f32 / 30.).tanh()).abs() < 1e-4);
        }
        Ok(())
    }

    fn input(g: &Gpu, data: &[f32]) -> Result<Buffer> {
        if g.activations == Activations::Bf16 {
            let packed: Vec<_> = data.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            g.metal.upload(&packed)
        } else {
            g.metal.upload(data)
        }
    }

    fn weights(g: &Gpu, kind: Kind, rows: usize, cols: usize) -> Result<Linear> {
        let mut raw: Vec<u8> = (0..kind.stride(cols)? * rows)
            .map(|i| (i * 73 + i / 29 + i / 83) as u8)
            .collect();
        for (j, block) in raw.chunks_exact_mut(kind.block().1).enumerate() {
            let scale = 0x1400 + (j % 1024) as u16;
            let off = match kind {
                Kind::BF16 => {
                    block[1] = 0x3b;
                    continue;
                }
                Kind::Q6K => 208,
                Kind::Q4K | Kind::Q5K => {
                    block[2..4].copy_from_slice(&0x105au16.to_le_bytes());
                    0
                }
                _ => 0,
            };
            block[off..off + 2].copy_from_slice(&scale.to_le_bytes());
        }
        g.linear(Matrix::new(&raw, kind, cols, rows)?, rows)
    }

    #[test]
    fn packed_vocabulary_and_draft_match_unpacked_tiles() -> Result<()> {
        // A non-multiple of 32 leaves the original IQ4_XS row layout intact.
        let cols = 512;
        for act in [Activations::Bf16, Activations::Fp32] {
            let g = Gpu::for_model(KvFormat::Bf16, act, true)?;
            let x = input(
                &g,
                &(0..9 * cols)
                    .map(|i| ((i * 53 + i / 7) % 115) as f32 / 64. - 0.875)
                    .collect::<Vec<_>>(),
            )?;
            for (kind, rows) in [(Kind::Iq4Xs, 96), (Kind::BF16, 544)] {
                let w = weights(&g, kind, rows, cols)?;
                let raw = weights(&g, kind, rows + 1, cols)?;
                assert_eq!(w.packed_head, kind == Kind::Iq4Xs);
                assert!(!raw.packed_head);
                let y = g.floats(9 * (rows + 1))?;
                let mut expected = vec![0.; 8 * (rows + 1)];
                g.execute_paths(8, &Paths::default(), Phase::Prefill, |p| {
                    p.rows(&raw, &x, &y, 1, 8)
                })?;
                gpu::get(&y, 0, &mut expected);
                for n in [1, 3, 7, 8] {
                    gpu::put(&y, 0, &vec![f32::NAN; (n + 1) * rows]);
                    g.execute(n, |p| p.rows(&w, &x, &y, 1, n))?;
                    let mut got = vec![0.; (n + 1) * rows];
                    gpu::get(&y, 0, &mut got);
                    assert!(got[n * rows..].iter().all(|v| v.is_nan()));
                    for (a, b) in got[..n * rows]
                        .chunks_exact(rows)
                        .zip(expected.chunks_exact(rows + 1))
                    {
                        assert_eq!(a, &b[..rows], "{kind:?} {act:?}, width={n}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn joint_attention_matches_independent_projections_and_masks_partial_rows() -> Result<()> {
        let g = Gpu::for_model(KvFormat::Bf16, Activations::Bf16, true)?;
        let b = Work::new(&g)?;
        let mut xs = Vec::new();
        for token in 0..3 {
            xs.push(input(
                &g,
                &(0..8 * H)
                    .map(|i| ((i * 53 + i / 7 + token * 31) % 115) as f32 / 64. - 0.875)
                    .collect::<Vec<_>>(),
            )?);
        }
        let widths = [3072, 1024, 1024, 3072, 24];
        let outputs = [&b.q, &b.k, &b.v, &b.gate, &b.sink];
        for kinds in [
            [Kind::Q8_0, Kind::Q6K, Kind::Q5K, Kind::Q4K, Kind::BF16],
            [Kind::Iq3Xxs, Kind::Q8_0, Kind::Q8_0, Kind::Q5K, Kind::BF16],
        ] {
            let mut w = Vec::new();
            for (kind, rows) in kinds.into_iter().zip(widths) {
                w.push(weights(&g, kind, rows, H)?);
            }
            for n in [1, 5, 8] {
                let ins = [&xs[0], &xs[1], &xs[2], &xs[0], &xs[0]];
                g.execute(n, |p| {
                    for i in 0..5 {
                        p.mul(&w[i], ins[i], outputs[i])
                    }
                })?;
                let expected = std::array::from_fn::<_, 5, _>(|i| {
                    let mut v = vec![0.; n * widths[i]];
                    gpu::get(outputs[i], 0, &mut v);
                    gpu::put(outputs[i], 0, &vec![f32::NAN; (n + 1) * widths[i]]);
                    v
                });
                g.execute(n, |p| {
                    p.ink_attention_projections(
                        [&w[0], &w[1], &w[2], &w[3], &w[4]],
                        [&xs[0], &xs[1], &xs[2]],
                        &b,
                    )
                })?;
                for (i, reference) in expected.iter().enumerate() {
                    let mut got = vec![0.; (n + 1) * widths[i]];
                    gpu::get(outputs[i], 0, &mut got);
                    assert!(got[reference.len()..].iter().all(|v| v.is_nan()));
                    assert_eq!(
                        &got[..reference.len()],
                        reference.as_slice(),
                        "projection {i}, n={n}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mixed_experts_keep_single_row_reductions_across_group_sizes() -> Result<()> {
        for act in [Activations::Bf16, Activations::Fp32] {
            check_expert_groups(act)?;
        }
        Ok(())
    }

    fn check_expert_groups(act: Activations) -> Result<()> {
        let g = Gpu::for_model(KvFormat::Fp32, act, true)?;
        let b = Work::new(&g)?;
        let x: Vec<f32> = (0..8 * 8 * H)
            .map(|i| {
                let value = ((i * 29) % 127) as f32 / 127. - 0.5;
                match act {
                    Activations::Fp32 => value,
                    Activations::Bf16 => f32::from_bits(value.to_bits() & 0xffff_0000),
                }
            })
            .collect();
        let input = input(&g, &x)?;
        let mut ids = [0f32; 64];
        for (i, id) in ids.iter_mut().enumerate() {
            // Every row has eight distinct experts. The first row's
            // experts occur 1..=8 times, crossing a group boundary.
            let (row, expert) = (i / 8, i % 8);
            *id = f32::from_bits((if row <= expert { expert } else { 8 + expert }) as u32);
        }
        gpu::put(&b.ids, 0, &ids);
        for kind in [
            Kind::Iq1S,
            Kind::Iq2Xxs,
            Kind::Iq2Xs,
            Kind::Iq2S,
            Kind::Q2_0,
            Kind::NvFp4,
        ] {
            let down = matches!(kind, Kind::Q2_0 | Kind::NvFp4);
            let cols = if down { H / 2 } else { H };
            let stride = kind.stride(cols)?;
            let mut bytes: Vec<u8> = (0..15 * stride * H)
                .map(|i| (i * 93 + i / 29 + 51) as u8)
                .collect();
            if kind != Kind::NvFp4 {
                for block in bytes.chunks_exact_mut(kind.block().1) {
                    block[..2].copy_from_slice(&[0, 0x24]);
                }
            }
            let w = g.linear(Matrix::new(&bytes, kind, cols, H * 15)?, H)?;
            let mut first = vec![0.; 8 * H];
            g.execute(1, |p| p.ink_experts(&w, &input, &b.pair, &b, down))?;
            gpu::get(&b.pair, 0, &mut first);
            g.execute(8, |p| {
                p.dispatch("route_init", 1, 1, &[&b.dispatch], &[144, 144]);
                p.dispatch(
                    "route_group",
                    128,
                    1,
                    &[&b.ids, &b.groups, &b.dispatch],
                    &[64, p.ink_group()],
                );
                p.ink_experts(&w, &input, &b.pair, &b, down);
            })?;
            let mut grouped = vec![0.; 64 * H];
            gpu::get(&b.pair, 0, &mut grouped);
            assert_eq!(
                first,
                &grouped[..8 * H],
                "{kind:?} changed with batch width"
            );
            // The first and last rows use distinct inputs and different experts.
            for slot in [0, 1, 2, 3, 4, 57, 62, 63] {
                let start = ids[slot].to_bits() as usize * H * stride;
                let mat = Matrix::new(&bytes[start..start + stride * H], kind, cols, H)?;
                let base = if down { slot * cols } else { slot / 8 * cols };
                let mut values = vec![0.; cols];
                for row in [0, 1, 2, 3, H - 1] {
                    bq_ops::decode_row(mat, row, &mut values)?;
                    let expected = values
                        .iter()
                        .zip(&x[base..base + cols])
                        .map(|(&a, &b)| a as f64 * b as f64)
                        .sum::<f64>() as f32;
                    let got = grouped[slot * H + row];
                    assert!(
                        (expected - got).abs() < 1e-3 + 1e-4 * expected.abs(),
                        "{kind:?} {slot}/{row}: {expected} vs {got}"
                    );
                }
            }
        }
        Ok(())
    }
}
