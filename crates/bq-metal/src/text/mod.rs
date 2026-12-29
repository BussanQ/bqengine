//! Native Metal text inference for Qwen4-35B-A3B and Inkling-2-Mini GGUF.
mod checkpoint;
mod draft;
pub use checkpoint::CacheReport;
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum KvFormat {
    Bf16,
    Fp32,
}
impl KvFormat {
    fn bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::Fp32 => 4,
        }
    }
}
/// Storage of activations passed to dense and routed projections.
/// Independent of KV storage. FP32 is the original inference mode.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub enum Activations {
    #[default]
    Fp32,
    Bf16,
}
impl Activations {
    pub(super) fn source(self, kernels: &str) -> String {
        let define = if self == Self::Bf16 {
            "#define BQ_ACT_BF16\n"
        } else {
            ""
        };
        let types = include_str!("../../../../kernels/quant/activation.metal");
        format!("{define}{types}\n{kernels}")
    }
    fn bytes(self) -> usize {
        if self == Self::Bf16 {
            2
        } else {
            4
        }
    }
}
mod embedding;
mod gpu;
mod inkling;
pub use inkling::{Inkling, InklingKernels};
mod layer;
mod sampling;
mod state;
#[cfg(test)]
mod tests;
mod tree;
mod verify;
use draft::Draft;
pub use verify::{Verification, VerifyRows};

use anyhow::{ensure, Context, Result};
use bq_formats::{Gguf, Weights};
use embedding::Embeddings;
use gpu::{Gpu, Linear, Load};
use layer::{Layer, Mixer};
use state::{State, Work};

const VOCAB: usize = 248320;
const BATCH: usize = 512;
// A short pass can write 15 linear rows alongside the nine live PLE
// taps. Large prompt chunks commit only the live tail after convolution.
const CONV_RING: usize = state::HISTORY_ROWS + 9;
// The DFlash2 configuration is validated on load. Its ring holds two
// windows to accommodate provisional rows without overwriting live keys.
const DRAFT_WINDOW: usize = 2048;
const DRAFT_RING: usize = DRAFT_WINDOW * 2;

// Prompt chunks can be split by a checkpoint at any position. Keep their
// reduction order independent of chunk length. All verification widths and
// the target-only decoder likewise use the same decode reductions.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
}
/// Up to 128 Ki input tokens plus the longest planned 1024-token completion.
pub const MAX_CONTEXT: usize = 131072 + 1024;

#[derive(Clone, Copy, Debug)]
pub struct Prediction {
    pub id: u32,
    pub logit: f32,
}

/// A single causal session. All GPU data is private; only an exclusive session
/// borrow can submit work or import/export a checkpoint.
pub struct Session<'a> {
    gpu: Gpu,
    emb: Embeddings<'a>,
    layers: Vec<Layer>,
    head: Mixer,
    output: Linear,
    work: Work,
    state: State,
    tokens: Vec<u32>,
    capacity: usize,
    // Only the prompt prefix is immutable across decode. Generated rows may
    // have used different reductions, even for an identical token sequence.
    resident_prompt: usize,
    draft: Option<Draft>,
    stats: Verification,
    sampling: sampling::Sampling,
    weights: (u64, Option<u64>),
    cache: Option<bq_cache::PrefixCache>,
    cache_step: usize,
}

fn validate(h: &Gguf) -> Result<usize> {
    ensure!(
        h.architecture.as_deref() == Some("qwen4exp"),
        "expected qwen4exp GGUF"
    );
    for (name, expected) in [
        ("embedding_length", 2048),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("rope.dimension_count", 64),
        ("expert_count", 256),
        ("expert_used_count", 8),
        ("expert_feed_forward_length", 512),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 16),
        ("ssm.time_step_rank", 32),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 256),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 8),
        ("ple.conv_kernel", 4),
        ("embedding_length_per_layer_input", 128),
    ] {
        ensure!(
            h.integer(&format!("qwen4exp.{name}"))? == expected,
            "unsupported Qwen4 {name}"
        );
    }
    let n = h.integer("qwen4exp.block_count")?;
    let extra = if h.has("qwen4exp.nextn_predict_layers") {
        h.integer("qwen4exp.nextn_predict_layers")?
    } else {
        0
    };
    ensure!(
        n.checked_sub(extra) == Some(40),
        "expected 40 target layers excluding MTP"
    );
    let types = h.integers("qwen4exp.attention.recurrent_layers")?;
    let ratios = h.integers("qwen4exp.attention.compress_ratios")?;
    ensure!(
        (0..40).all(|i| types.get(i) == Some(&u64::from(i % 4 != 3))
            && (i % 4 != 3 || ratios.get(i) == Some(&4))),
        "unsupported attention schedule"
    );
    ensure!(
        h.real("qwen4exp.rope.freq_base")? == 1e7
            && h.real("qwen4exp.attention.layer_norm_rms_epsilon")? == 1e-6,
        "unsupported RoPE base or norm epsilon"
    );
    let ple = h.integers("qwen4exp.ple.layers")?;
    ensure!(ple.len() == 1 && ple[0] < 40, "expected one PLE layer");
    Ok(ple[0] as usize)
}

impl<'a> Session<'a> {
    pub fn new(model: &'a Weights, capacity: usize, ple_rows: usize) -> Result<Self> {
        Self::load(model, capacity, ple_rows, None, KvFormat::Fp32)
    }
    pub fn load(
        model: &'a Weights,
        capacity: usize,
        ple_rows: usize,
        file: Option<&bq_formats::DFlash2>,
        format: KvFormat,
    ) -> Result<Self> {
        Self::load_with_budget(model, capacity, ple_rows, file, format, None)
    }
    /// Limit shared Metal buffers while loading, then check the largest KV growth
    /// before accepting requests. File pages and CPU-side cache quotas are separate.
    pub fn load_with_budget(
        model: &'a Weights,
        capacity: usize,
        ple_rows: usize,
        file: Option<&bq_formats::DFlash2>,
        format: KvFormat,
        limit: Option<usize>,
    ) -> Result<Self> {
        Self::load_with_activations(
            model,
            capacity,
            ple_rows,
            file,
            format,
            limit,
            Activations::Fp32,
        )
    }
    pub fn load_with_activations(
        model: &'a Weights,
        capacity: usize,
        ple_rows: usize,
        file: Option<&bq_formats::DFlash2>,
        format: KvFormat,
        limit: Option<usize>,
        activations: Activations,
    ) -> Result<Self> {
        ensure!(
            file.is_none_or(|d| d.target() == bq_formats::DraftTarget::Qwen4),
            "Qwen4 requires its own DFlash2 draft"
        );
        let ple = validate(model.header())?;
        ensure!(
            (1..=MAX_CONTEXT).contains(&capacity)
                && capacity as u64 <= model.header().integer("qwen4exp.context_length")?,
            "context length out of range"
        );
        let emb = Embeddings::new(model, ple_rows)?;
        let mut gpu = Gpu::with_activations(format, activations)?;
        gpu.metal.allocation_limit = limit;
        ensure!(
            gpu.metal.unified_memory(),
            "Qwen4 text inference requires unified memory"
        );
        let draft = file.map(|f| Draft::new(&gpu, f)).transpose()?;
        let mut l = Load {
            gpu: &gpu,
            model,
            prefix: String::new(),
        };
        let head = Mixer::load(&l, "output_hc", true)?;
        let output = l.linear("output.weight", 2048, VOCAB)?;
        let mut layers = Vec::with_capacity(40);
        for i in 0..40 {
            l.prefix = format!("blk.{i}.");
            layers.push(Layer::load(&l, i, ple).with_context(|| format!("layer {i}"))?);
        }
        let work = Work::new(&gpu, capacity)?;
        let state = State::new(&gpu, capacity, draft.is_some(), format)?;
        let weights = (model.identity(), file.map(|f| f.identity()));
        if let Some(limit) = limit {
            let required = gpu.allocated() + state.growth_bytes();
            ensure!(
                required <= limit,
                "Metal budget exceeded: need {} MiB including KV growth, limit {} MiB",
                required.div_ceil(1 << 20),
                limit >> 20
            );
        }
        Ok(Self {
            gpu,
            emb,
            layers,
            head,
            output,
            work,
            state,
            tokens: vec![],
            capacity,
            resident_prompt: 0,
            draft,
            stats: Verification::default(),
            sampling: Default::default(),
            weights,
            cache: None,
            cache_step: 0,
        })
    }
    /// Currently allocated and projected shared Metal bytes, not process RSS.
    pub fn metal_bytes(&self) -> (usize, usize) {
        let used = self.gpu.allocated();
        (used, used + self.state.growth_bytes())
    }
    /// Logical expert weights bound directly to their GGUF pages. Excludes
    /// page-alignment padding, which is counted by the Metal allocation meter.
    pub fn mapped_expert_bytes(&self) -> usize {
        self.gpu.mapped_expert_bytes.get()
    }

    /// Metal device bytes observed at buffer allocations and when reporting.
    /// Includes mapped Metal buffers and overlapping KV allocations. Excludes
    /// other file pages and CPU caches.
    pub fn metal_peak_bytes(&self) -> usize {
        self.gpu.metal.peak_bytes()
    }
    pub fn reset(&mut self) {
        self.tokens.clear();
        self.resident_prompt = 0;
        self.state.delta_offset = 0;
        self.stats = Verification::default();
    }
    pub fn ple_stats(&self) -> (usize, usize) {
        (self.emb.cache.hits, self.emb.cache.misses)
    }

    fn forward(
        &mut self,
        input: &[u32],
        outputs: usize,
        paths: &tree::Paths,
        phase: Phase,
        update_draft: bool,
    ) -> Result<Vec<Prediction>> {
        let pos = self.tokens.len();
        let n = input.len();
        ensure!(
            (1..=BATCH).contains(&n)
                && outputs <= n.min(state::HISTORY_ROWS)
                && pos + n <= self.capacity,
            "inference batch exceeds context or output capacity"
        );
        ensure!(
            outputs <= 1
                || n <= self.state.slots
                || (n == state::HISTORY_ROWS
                    && outputs == n
                    && paths.0[0] == 0
                    && self.state.slots == state::SLOTS),
            "insufficient rollback slots"
        );
        self.state.reserve(&self.gpu, pos + n, pos)?;
        let b = &self.work;
        let s = &self.state;
        let draft = self.draft.as_ref().filter(|_| update_draft);
        let draws = self.sampling.draws(pos, n - outputs, outputs, paths);
        self.emb.prepare(&self.tokens, input, b, paths)?;
        self.gpu.execute_paths(n, paths, phase, |p| {
            for (index, layer) in self.layers.iter().enumerate() {
                let tap = draft.and_then(|_| Draft::tap(index));
                layer.forward(p, b, s, pos as u32, outputs > 1, tap);
            }
            if outputs > 0 {
                self.head.mix(p, b);
                p.rows(&self.output, &b.mixed, b.logits(), n - outputs, outputs);
                p.rank(b, outputs, 1);
                draws.encode(p, b);
            }
            if let Some(draft) = draft {
                draft.inject(p, b, s, pos as u32);
            }
        })?;
        draws.read(b)
    }
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<Prediction> {
        ensure!(
            !prompt.is_empty() && prompt.len() <= self.capacity - self.tokens.len(),
            "empty prompt or context exceeded"
        );
        let end = self.tokens.len() + prompt.len();
        // The entire prompt length is already known. Reserve its KV once,
        // avoiding repeated copies and overlapping two large live layers.
        self.state.reserve(&self.gpu, end, self.tokens.len())?;
        let mut last = None;
        for chunk in prompt.chunks(BATCH) {
            let remaining = end - self.tokens.len() - chunk.len();
            // No proposal can see chunks wholly outside the window at the
            // next committed cursor. Each checkpoint ends a prefill call, so
            // it still gets all the draft keys needed for an exact restart.
            let output = self.forward(
                chunk,
                usize::from(remaining == 0),
                &tree::Paths::default(),
                Phase::Prefill,
                remaining < DRAFT_WINDOW,
            )?;
            self.tokens.extend_from_slice(chunk);
            last = output.last().copied();
        }
        last.context("missing prefill output")
    }
}
