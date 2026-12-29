//! DFlash2: inject committed target features into a sliding KV ring, then run
//! one causal noise block (anchor followed by mask tokens). The draft never
//! commits a token. The target verifies every edge, including copied text.
use super::gpu::{self, Gpu, Linear, Pass};
use super::{State, Work, VOCAB};
use crate::Buffer;
use anyhow::{ensure, Result};
use bq_formats::DFlash2;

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
        if self.gpu.inkling_tiles() {
            return self.gpu.pack_inkling(m, rows, None, true);
        }
        self.gpu.linear(m, rows)
    }
    pub(super) fn values(&self, name: &str, dims: &[usize]) -> Result<Buffer> {
        let key = format!("{}{name}", self.prefix);
        self.gpu.values(self.file.tensor(&key, dims)?, &key)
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
        p.norm(&b.hidden, &self.norm, &b.norm, 1);
        p.mul(&self.dynamic, &b.norm, &b.dynamic);
        p.run(
            "draft_conv",
            64,
            &[&b.norm, &b.dynamic, &self.base, &b.mixed],
            &[0],
        );
    }
    fn residual(&self, p: &Pass<'_>, b: &Work) {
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
        p.mul(&self.k, &b.mixed, &b.key);
        p.mul(&self.v, &b.mixed, &b.value);
        p.run("draft_kv", 2, &[&b.key, &b.value, &self.kn, cache], &[pos]);
    }
    fn noise(&self, p: &Pass<'_>, b: &Work, cache: &Buffer, pos: u32) {
        self.attention.input(p, b);
        p.mul(&self.q, &b.mixed, &b.qkvz);
        self.kv(p, b, cache, pos);
        p.run("draft_q", 16, &[&b.qkvz, &self.qn, &b.query], &[pos]);
        p.attend(b, cache, pos, 128);
        p.mul(&self.o, &b.context, &b.output);
        self.attention.residual(p, b);
        self.ffn.input(p, b);
        p.mul(&self.gate, &b.mixed, &b.gate);
        p.mul(&self.up, &b.mixed, &b.up);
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
        p.norm(&b.output, &self.hidden_norm, &b.mixed, 1);
        for (block, cache) in self.blocks.iter().zip(&s.draft) {
            block.kv(p, b, cache, pos);
        }
    }
    pub fn propose(&self, p: &Pass<'_>, b: &Work, s: &State, head: &Linear, pos: u32, anchor: u32) {
        for (block, cache) in self.blocks.iter().zip(&s.draft) {
            block.noise(p, b, cache, pos);
        }
        p.norm(&b.hidden, &self.norm, &b.mixed, 1);
        // The anchor isn't a prediction. Skip its expensive vocabulary projection.
        let n = p.n - 1;
        p.rows(head, &b.mixed, b.logits(), 1, n);
        p.rows(&self.gate, &b.mixed, &b.active, 1, n);
        p.rank(b, n, 16);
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
) -> Result<super::tree::Tree> {
    let mut top = [0.; 7 * 16 * 2];
    let mut lattice = [0.; 7 * 256];
    gpu::get(&b.top, 0, &mut top[..n * 32]);
    gpu::get(&b.scratch, 0, &mut lattice[..n * 256]);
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
