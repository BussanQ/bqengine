//! DFlash2: inject committed target features into a sliding KV ring, then run
//! one causal noise block (anchor followed by mask tokens). The draft never
//! commits a token. The target verifies every edge, including copied text.
use super::gpu::{self, Gpu, Linear, Pass};
use super::{State, Work, VOCAB};
use crate::Buffer;
use anyhow::{ensure, Result};
use bq_formats::DFlash2;

// Splash QwenHybridLayout / DFlashDraft::proposesFrom. Include the
// anchor and up to 63 committed IDs. Special tokens stay in every subset.
pub(super) const TRAILING: usize = 248_000;
fn draft_leading(history: &[u32], anchor: u32) -> usize {
    let high = std::iter::once(anchor)
        .chain(history.iter().rev().take(63).copied())
        .filter(|&id| id < TRAILING as u32)
        .max()
        .unwrap_or(0);
    match high {
        0..95_744 => 95_744,
        95_744..148_288 => 148_288,
        _ => TRAILING,
    }
}

pub(super) struct Load<'a> {
    pub(super) gpu: &'a Gpu,
    pub(super) file: &'a DFlash2,
    pub(super) prefix: String,
}
impl Load<'_> {
    pub(super) fn linear(&self, name: &str, cols: usize, rows: usize) -> Result<Linear> {
        let m = self
            .file
            .tensor(&format!("{}{name}.weight", self.prefix), &[rows, cols])?;
        if self.gpu.inkling_tiles() || self.gpu.qwen_tiles() {
            return self.gpu.pack_tiles(m, rows, None, true);
        }
        self.gpu.linear(m, rows)
    }
    pub(super) fn values(&self, name: &str, dims: &[usize]) -> Result<Buffer> {
        let key = format!("{}{name}", self.prefix);
        self.gpu.values(self.file.tensor(&key, dims)?, &key)
    }
}

fn norm(p: &Pass<'_>, input: &Buffer, weight: &Buffer, out: &Buffer) {
    if p.uses_qwen_tiles() {
        p.grid("qwen_draft_norm", (p.n, 1), 8, &[input, weight, out], &[]);
    } else {
        p.norm(input, weight, out, 1);
    }
}

fn draft_rope(p: &Pass<'_>, b: &Work, pos: u32) {
    if let Some(rotary) = &b.rotary {
        p.grid(
            "qwen_draft_rope",
            (p.n, 1),
            2,
            &[&rotary.draft, &rotary.table],
            &[pos],
        );
    }
}

struct Conv {
    norm: Buffer,
    base: Buffer,
    dynamic: Linear,
}
impl Conv {
    fn load(l: &Load<'_>, section: &str, norm: &str) -> Result<Self> {
        Ok(Self {
            norm: l.values(norm, &[2048])?,
            base: l.values(&format!("{section}.base_kernel"), &[2, 2, 2048])?,
            dynamic: l.linear(&format!("{section}.kernel_projection"), 2048, 512)?,
        })
    }
    fn input(&self, p: &Pass<'_>, b: &Work) {
        norm(p, &b.hidden, &self.norm, &b.norm);
        p.mul(&self.dynamic, &b.norm, &b.dynamic);
        p.run(
            "draft_conv",
            64,
            &[&b.norm, &b.dynamic, &self.base, &b.mixed],
            &[0],
        );
    }
    fn residual(&self, p: &Pass<'_>, b: &Work) {
        if p.uses_qwen_tiles() {
            return p.grid(
                "qwen_draft_conv",
                (8, p.n),
                8,
                &[&b.output, &b.dynamic, &self.base, &b.hidden],
                &[],
            );
        }
        p.run(
            "draft_residual",
            64,
            &[&b.output, &b.dynamic, &self.base, &b.hidden],
            &[1],
        );
    }
}

struct Block {
    attention: Conv,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    qn: Buffer,
    kn: Buffer,
    ffn: Conv,
    gate: Linear,
    up: Linear,
    down: Linear,
}
impl Block {
    fn load(l: &Load<'_>) -> Result<Self> {
        Ok(Self {
            attention: Conv::load(l, "attention_conv", "input_layernorm.weight")?,
            q: l.linear("self_attn.q_proj", 2048, 2048)?,
            k: l.linear("self_attn.k_proj", 2048, 256)?,
            v: l.linear("self_attn.v_proj", 2048, 256)?,
            o: l.linear("self_attn.o_proj", 2048, 2048)?,
            qn: l.values("self_attn.q_norm.weight", &[128])?,
            kn: l.values("self_attn.k_norm.weight", &[128])?,
            ffn: Conv::load(l, "mlp_conv", "post_attention_layernorm.weight")?,
            gate: l.linear("mlp.gate_proj", 2048, 6144)?,
            up: l.linear("mlp.up_proj", 2048, 6144)?,
            down: l.linear("mlp.down_proj", 6144, 2048)?,
        })
    }
    fn kv(&self, p: &Pass<'_>, b: &Work, cache: &Buffer, pos: u32) {
        p.joint(&b.mixed, &[(&self.k, &b.key), (&self.v, &b.value)]);
        if let Some(rotary) = &b.rotary {
            return p.grid(
                "qwen_draft_qkv",
                (2, p.n),
                8,
                &[
                    &b.qkvz,
                    &b.key,
                    &b.value,
                    &self.qn,
                    &self.kn,
                    &rotary.table,
                    cache,
                    &b.query,
                ],
                &[pos, p.n as u32, 1],
            );
        }
        p.run("draft_kv", 2, &[&b.key, &b.value, &self.kn, cache], &[pos]);
    }
    fn noise(&self, p: &Pass<'_>, b: &Work, cache: &Buffer, pos: u32) {
        self.attention.input(p, b);
        if let Some(rotary) = &b.rotary {
            p.joint(
                &b.mixed,
                &[(&self.q, &b.qkvz), (&self.k, &b.key), (&self.v, &b.value)],
            );
            p.grid(
                "qwen_draft_qkv",
                (18, 8),
                8,
                &[
                    &b.qkvz,
                    &b.key,
                    &b.value,
                    &self.qn,
                    &self.kn,
                    &rotary.table,
                    cache,
                    &b.query,
                ],
                &[pos, p.n as u32, 0],
            );
            let tiles = (pos as usize).min(super::DRAFT_WINDOW).div_ceil(128);
            if tiles > 0 {
                p.grid(
                    "qwen_draft_window",
                    (tiles * 8, 2),
                    8,
                    &[cache, &b.scratch],
                    &[pos],
                );
            }
            // The QKV projection is dead. Reuse it for four groups of
            // four 32 x (128 + 2) attention partials.
            p.grid(
                "qwen_draft_attend",
                (4, 4),
                8,
                &[&b.query, &b.scratch, &b.qkvz],
                &[pos],
            );
            p.grid("qwen_draft_reduce", (4, 1), 8, &[&b.qkvz, &b.context], &[]);
        } else {
            p.mul(&self.q, &b.mixed, &b.qkvz);
            self.kv(p, b, cache, pos);
            p.run("draft_q", 16, &[&b.qkvz, &self.qn, &b.query], &[pos]);
            p.attend(b, cache, pos, 128);
        }
        p.mul(&self.o, &b.context, &b.output);
        self.attention.residual(p, b);
        self.ffn.input(p, b);
        p.joint(&b.mixed, &[(&self.gate, &b.gate), (&self.up, &b.up)]);
        p.run("swiglu", 192, &[&b.gate, &b.up, &b.gated], &[6144]);
        p.mul(&self.down, &b.gated, &b.output);
        self.ffn.residual(p, b);
    }
}

pub(super) struct Draft {
    fc: Linear,
    hidden_norm: Buffer,
    blocks: Vec<Block>,
    norm: Buffer,
    gate: Linear,
    prev: Buffer,
    next: Buffer,
}
impl Draft {
    pub fn new(gpu: &Gpu, file: &DFlash2) -> Result<Self> {
        let mut l = Load {
            gpu,
            file,
            prefix: String::new(),
        };
        let fc = l.linear("fc", 10240, 2048)?;
        let hidden_norm = l.values("hidden_norm.weight", &[2048])?;
        let norm = l.values("norm.weight", &[2048])?;
        let gate = l.linear("candidate_selector.hidden_projection", 2048, 256)?;
        let codebook = |name| gpu.metal.upload(file.tensor(name, &[VOCAB, 256])?.bytes());
        let prev = codebook("candidate_selector.predecessor_codebook")?;
        let next = codebook("candidate_selector.successor_codebook")?;
        // These two BF16 tables are not packed Linear projections.
        // Both are first read after the entire prompt is processed.
        gpu.track_draft_weight(&prev);
        gpu.track_draft_weight(&next);
        let mut blocks = Vec::new();
        for i in 0..5 {
            l.prefix = format!("layers.{i}.");
            blocks.push(Block::load(&l)?);
        }
        Ok(Self {
            fc,
            hidden_norm,
            blocks,
            norm,
            gate,
            prev,
            next,
        })
    }
    // The config names target *outputs*. For Qwen4 this is the attention
    // input of the following layer, not the average of the four HC streams.
    pub fn tap(layer: usize) -> Option<u32> {
        DFlash2::LAYERS
            .iter()
            .position(|&i| layer == i + 1)
            .map(|i| i as u32)
    }
    pub fn inject(&self, p: &Pass<'_>, b: &Work, s: &State, pos: u32) {
        p.mul(&self.fc, &b.taps, &b.output);
        norm(p, &b.output, &self.hidden_norm, &b.mixed);
        draft_rope(p, b, pos);
        for (block, cache) in self.blocks.iter().zip(&s.draft) {
            block.kv(p, b, cache, pos);
        }
    }
    pub fn propose(
        &self,
        p: &Pass<'_>,
        b: &Work,
        s: &State,
        head: &Linear,
        history: &[u32],
        anchor: u32,
    ) {
        let pos = history.len() as u32;
        draft_rope(p, b, pos);
        for (block, cache) in self.blocks.iter().zip(&s.draft) {
            block.noise(p, b, cache, pos);
        }
        norm(p, &b.hidden, &self.norm, &b.mixed);
        // The anchor isn't a prediction. Skip its expensive vocabulary projection.
        let n = p.n - 1;
        if p.uses_qwen_tiles() {
            p.qwen_draft_head(b, head, draft_leading(history, anchor));
        } else {
            p.rows(head, &b.mixed, b.logits(), 1, n);
            p.rank(b, n, 16);
        }
        p.rows(&self.gate, &b.mixed, &b.active, 1, n);
        p.dispatch(
            "transition",
            256,
            n,
            &[&b.top, &b.active, &self.prev, &self.next, &b.scratch],
            &[anchor, VOCAB as u32, 0],
        );
    }
}

pub(super) fn proposals(
    b: &Work,
    n: usize,
    anchor: u32,
    mode: super::VerifyRows,
    stop: impl Fn(u32) -> bool,
    history: Option<&[u32]>,
) -> Result<super::tree::Tree> {
    let mut top = [0.; 7 * 16 * 2];
    let mut lattice = [0.; 7 * 256];
    gpu::get(&b.top, 0, &mut top[..n * 32]);
    gpu::get(&b.scratch, 0, &mut lattice[..n * 256]);
    if let Some(history) = history {
        return super::selector::select::<VOCAB>(
            &top[..n * 32],
            &lattice[..n * 256],
            history,
            mode,
            stop,
        );
    }
    select(
        &top[..n * 32],
        &lattice[..n * 256],
        anchor,
        mode,
        stop,
        VOCAB,
    )
}

struct Edge {
    id: u32,
    parent: usize,
    rank: usize,
    depth: usize,
    mass: f32,
}

// Best-first expansion: the score of a child is its parent's probability
// times the transition probability conditioned on that particular parent.
pub(super) fn select(
    top: &[f32],
    lattice: &[f32],
    anchor: u32,
    mode: super::VerifyRows,
    stop: impl Fn(u32) -> bool,
    vocab: usize,
) -> Result<super::tree::Tree> {
    let levels = top.len() / 32;
    ensure!(
        top.as_chunks::<2>()
            .0
            .iter()
            .all(|c| c[0].to_bits() < vocab as u32 && c[1].is_finite()),
        "invalid draft candidate"
    );
    ensure!(
        lattice.iter().all(|x| x.is_finite()),
        "invalid draft transition"
    );
    let mut tree = super::tree::Tree::chain(anchor, &[]);
    let mut frontier = Vec::with_capacity(levels * 16);
    let mut last = Edge {
        id: anchor,
        parent: 0,
        rank: 0,
        depth: 0,
        mass: 1.,
    };
    let mut expected = 1.;
    while tree.ids.len() <= levels {
        let base = last.depth * 256 + last.rank * 16;
        let scores = &lattice[base..base + 16];
        let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: [f32; 16] = std::array::from_fn(|i| (scores[i] - peak).exp());
        let scale = last.mass / weights.iter().sum::<f32>();
        for (rank, w) in weights.into_iter().enumerate() {
            let id = top[last.depth * 32 + rank * 2].to_bits();
            if !stop(id) {
                frontier.push(Edge {
                    id,
                    parent: tree.ids.len() - 1,
                    rank,
                    depth: last.depth + 1,
                    mass: w * scale,
                });
            }
        }
        if frontier.is_empty() {
            break;
        }
        let k = (1..frontier.len()).fold(0, |a, i| {
            if frontier[i].mass > frontier[a].mass {
                i
            } else {
                a
            }
        });
        last = frontier.swap_remove(k);
        // Estimate marginal gain per extra row. The draft and dense weights
        // are a shared fixed cost, whereas experts scale with the row count.
        if mode == super::VerifyRows::Auto
            && tree.ids.len() >= 2
            && last.mass * (7. + tree.ids.len() as f32) < expected
        {
            break;
        }
        expected += last.mass;
        tree.parents.push(last.parent);
        tree.ids.push(last.id);
    }
    Ok(tree)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn draft_ranges_follow_the_last_64_ids_including_the_anchor() {
        assert_eq!(draft_leading(&[], 95_743), 95_744);
        assert_eq!(draft_leading(&[1, 2], 95_744), 148_288);
        assert_eq!(draft_leading(&[148_287, 248_000], 248_319), 148_288);
        assert_eq!(draft_leading(&[148_288], 0), TRAILING);
        assert_eq!(draft_leading(&[], 247_999), TRAILING);
        let mut history = [248_000; 64];
        history[0] = 200_000;
        assert_eq!(draft_leading(&history, 0), 95_744);
        history[1] = 200_000;
        assert_eq!(draft_leading(&history, 0), TRAILING);
    }

    #[test]
    fn selector_conditions_on_predecessor() {
        let mut pairs = [0.; 64];
        for (i, p) in pairs.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            p[0] = f32::from_bits(i as u32);
        }
        let mut scores = [0.; 512];
        scores[3] = 10.;
        scores[256 + 5] = 5.;
        scores[256 + 3 * 16 + 7] = 10.;
        let p = select(
            &pairs,
            &scores,
            42,
            super::super::VerifyRows::Auto,
            |_| false,
            VOCAB,
        )
        .unwrap();
        assert_eq!(p.ids, [42, 3, 23]);
        assert_eq!(p.parents, [0, 0, 1]);
        scores[4] = 9.9;
        scores[256 + 3 * 16 + 7] = 0.;
        let p = select(
            &pairs,
            &scores,
            42,
            super::super::VerifyRows::All,
            |_| false,
            VOCAB,
        )
        .unwrap();
        assert_eq!(p.ids, [42, 3, 4]);
        assert_eq!(p.parents, [0, 0, 0]);
        assert!(
            select(
                &pairs,
                &scores,
                42,
                super::super::VerifyRows::Auto,
                |_| { true },
                VOCAB
            )
            .unwrap()
            .ids == [42]
        );
        assert_eq!(
            (0..40)
                .filter(|&n| Draft::tap(n).is_some())
                .collect::<Vec<_>>(),
            [20, 24, 28, 32, 36]
        );
    }
}
