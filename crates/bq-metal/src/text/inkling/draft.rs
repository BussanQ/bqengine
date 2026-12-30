//! Inkling's non-causal noise block, independent of the causal target KV.
use super::super::{
    draft::{select, Load},
    tree::Tree,
    VerifyRows,
};
use super::{
    gpu::{self, Linear, Pass},
    state::State,
    Buffer, Gpu, Work, DRAFT_RING, H, PADDED, VOCAB,
};
use anyhow::Result;
use bq_formats::DFlash2;

struct Conv {
    norm: Buffer,
    base: Buffer,
    dynamic: Linear,
}
impl Conv {
    fn load(l: &Load<'_>, prefix: &str, key: &str) -> Result<Self> {
        Ok(Self {
            norm: l.values(key, &[H])?,
            base: l.values(&format!("{prefix}.base_kernel"), &[2, 2, H])?,
            dynamic: l.linear(&format!("{prefix}.kernel_projection"), H, 576)?,
        })
    }
    fn input(&self, p: &Pass<'_>, b: &Work) {
        p.ink_norm(&b.hidden, &self.norm, &b.norm[0]);
        p.mul(&self.dynamic, &b.norm[0], &b.dynamic);
        p.run(
            "ink_draft_input",
            H / 32,
            &[&b.norm[0], &b.dynamic, &self.base, &b.norm[1]],
            &[],
        );
    }
    fn residual(&self, p: &Pass<'_>, b: &Work) {
        p.run(
            "ink_draft_out",
            H / 32,
            &[&b.output, &b.dynamic, &self.base, &b.hidden],
            &[],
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
    mlp: Conv,
    gate: Linear,
    up: Linear,
    down: Linear,
}
impl Block {
    fn load(l: &Load<'_>) -> Result<Self> {
        Ok(Self {
            attention: Conv::load(l, "attention_conv", "input_layernorm.weight")?,
            q: l.linear("self_attn.q_proj", H, 4096)?,
            k: l.linear("self_attn.k_proj", H, 1024)?,
            v: l.linear("self_attn.v_proj", H, 1024)?,
            o: l.linear("self_attn.o_proj", 4096, H)?,
            qn: l.values("self_attn.q_norm.weight", &[128])?,
            kn: l.values("self_attn.k_norm.weight", &[128])?,
            mlp: Conv::load(l, "mlp_conv", "post_attention_layernorm.weight")?,
            gate: l.linear("mlp.gate_proj", H, 6912)?,
            up: l.linear("mlp.up_proj", H, 6912)?,
            down: l.linear("mlp.down_proj", 6912, H)?,
        })
    }
    fn kv(&self, p: &Pass<'_>, b: &Work, cache: &Buffer, pos: u32, query: bool) {
        if query {
            p.joint(
                &b.norm[1],
                &[(&self.q, &b.q), (&self.k, &b.k), (&self.v, &b.v)],
            );
        } else {
            p.joint(&b.norm[1], &[(&self.k, &b.k), (&self.v, &b.v)]);
        }
        p.run("ink_draft_kv", 8, &[&b.k, &b.v, &self.kn, cache], &[pos]);
    }
    fn noise(&self, p: &Pass<'_>, b: &Work, cache: &Buffer, pos: u32) {
        self.attention.input(p, b);
        self.kv(p, b, cache, pos, true);
        p.run("ink_draft_q", 32, &[&b.q, &self.qn, &b.draft_q], &[pos]);
        p.grid(
            "ink_noise_attention",
            (32, p.n),
            4,
            &[
                &b.draft_q, cache, &b.rel, &b.rel, &b.sink, &b.gate, &b.context,
            ],
            &[pos, DRAFT_RING as u32, 2048, p.n as u32],
        );
        p.mul(&self.o, &b.context, &b.output);
        self.attention.residual(p, b);
        self.mlp.input(p, b);
        p.joint(
            &b.norm[1],
            &[(&self.gate, &b.pair), (&self.up, &b.draft_up)],
        );
        p.run("ink_glu", 6912 / 32, &[&b.pair, &b.draft_up, &b.gated], &[]);
        p.mul(&self.down, &b.gated, &b.output);
        self.mlp.residual(p, b);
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
        let fc = l.linear("fc", 4 * H, H)?;
        let hidden_norm = l.values("hidden_norm.weight", &[H])?;
        let norm = l.values("norm.weight", &[H])?;
        let gate = l.linear("candidate_selector.hidden_projection", H, 256)?;
        let table = |name| gpu.metal.upload(file.tensor(name, &[PADDED, 256])?.bytes());
        let prev = table("candidate_selector.predecessor_codebook")?;
        let next = table("candidate_selector.successor_codebook")?;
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
    pub fn inject(&self, p: &Pass<'_>, b: &Work, s: &State, pos: u32) {
        p.mul(&self.fc, &b.taps, &b.output);
        p.ink_norm(&b.output, &self.hidden_norm, &b.norm[1]);
        for (layer, cache) in self.blocks.iter().zip(&s.draft) {
            layer.kv(p, b, cache, pos, false);
        }
    }
    pub fn propose(&self, p: &Pass<'_>, b: &Work, s: &State, head: &Linear, pos: u32, anchor: u32) {
        for (layer, cache) in self.blocks.iter().zip(&s.draft) {
            layer.noise(p, b, cache, pos);
        }
        p.ink_norm(&b.hidden, &self.norm, &b.norm[0]);
        let n = p.n - 1;
        super::project_logits(p, b, head, n, true);
        p.rows(&self.gate, &b.norm[0], &b.select, 1, n);
        p.dispatch(
            "transition",
            256,
            n,
            &[&b.top, &b.select, &self.prev, &self.next, &b.mix],
            &[anchor, VOCAB as u32, 30],
        );
    }
    pub fn candidates(
        &self,
        b: &Work,
        n: usize,
        anchor: u32,
        mode: VerifyRows,
        stop: impl Fn(u32) -> bool,
        history: Option<&[u32]>,
    ) -> Result<Tree> {
        let mut top = [0.; 7 * 32];
        let mut scores = [0.; 7 * 256];
        gpu::get(&b.top, 0, &mut top[..n * 32]);
        gpu::get(&b.mix, 0, &mut scores[..n * 256]);
        if let Some(history) = history {
            return super::super::selector::select::<VOCAB>(
                &top[..n * 32],
                &scores[..n * 256],
                history,
                mode,
                stop,
            );
        }
        select(
            &top[..n * 32],
            &scores[..n * 256],
            anchor,
            mode,
            stop,
            VOCAB,
        )
    }
}
