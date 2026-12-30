use super::{gpu::put, Work, VOCAB};
use anyhow::{ensure, Context, Result};
use bq_cache::Rows;
use bq_formats::Weights;
use bq_ops::decode_row;
use bq_tensor::Matrix;

pub(super) struct Embeddings<'a> {
    pub tokens: Matrix<'a>,
    round_tokens: bool,
    table: Matrix<'a>,
    heads: [(u64, u64); 16],
    multipliers: [u64; 3],
    eos: u32,
    pub cache: Rows,
    keys: Vec<usize>,
    values: Vec<f32>,
}
impl<'a> Embeddings<'a> {
    pub fn new(model: &'a Weights, rows: usize, round_tokens: bool) -> Result<Self> {
        let h = model.header();
        let tokens = model.tensor("token_embd.weight", &[2048, VOCAB])?;
        let offsets = h.integers("qwen4exp.ple.head_offsets")?;
        let sizes = h.integers("qwen4exp.ple.head_vocab_sizes")?;
        ensure!(
            offsets.len() == 16 && sizes.len() == 16,
            "expected 16 PLE heads"
        );
        let mut total = 0;
        let mut heads = [(0, 0); 16];
        for i in 0..16 {
            ensure!(
                sizes[i] > 0 && offsets[i] == total,
                "non-contiguous PLE table"
            );
            heads[i] = (offsets[i], sizes[i]);
            total = total.checked_add(sizes[i]).context("PLE size overflow")?;
        }
        // The on-disk table can include padding after the last head. Never hash into it.
        let name = "per_layer_token_embd.weight";
        let shape = model.dimensions(name)?;
        ensure!(
            shape.len() == 2 && shape[0] == 128 && shape[1] >= usize::try_from(total)?,
            "truncated PLE table"
        );
        let table = model.tensor(name, shape)?;
        let multipliers = h
            .integers("qwen4exp.ple.layer_multipliers")?
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected three PLE multipliers"))?;
        let eos = u32::try_from(h.integer("qwen4exp.ple.eos_token_id")?)?;
        Ok(Self {
            tokens,
            round_tokens,
            table,
            heads,
            multipliers,
            eos,
            cache: Rows::new(128, rows)?,
            keys: Vec::new(),
            values: Vec::new(),
        })
    }
    fn token(&self, id: u32, x: &mut [f32; 2048]) -> Result<()> {
        decode_row(self.tokens, id as usize, x)?;
        // gguf_embed_iq4nl rounds before copying into the four FP32 streams.
        if self.round_tokens {
            for v in x {
                let bits = v.to_bits();
                *v = f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
            }
        }
        Ok(())
    }
    pub fn noise(&self, anchor: u32, n: usize, work: &Work) -> Result<()> {
        let mut row = [0.; 2048];
        self.token(anchor, &mut row)?;
        put(&work.hidden, 0, &row);
        self.token(bq_formats::DFlash2::MASK, &mut row)?;
        for t in 1..n {
            put(&work.hidden, t * 2048, &row);
        }
        Ok(())
    }
    pub fn prepare(
        &mut self,
        history: &[u32],
        input: &[u32],
        work: &Work,
        paths: &super::tree::Paths,
    ) -> Result<()> {
        let mut committed = [self.eos; 2];
        for (dst, &id) in committed
            .iter_mut()
            .zip(history.iter().rev().take_while(|&&id| id != self.eos))
        {
            *dst = id;
        }
        let mut recent = [committed; super::QWEN_TILE_BATCH];
        let mut x = [0.; 2048];
        self.keys.clear();
        for (t, &id) in input.iter().enumerate() {
            let prev = if t == 0 {
                committed
            } else {
                recent[paths.parent(t)]
            };
            recent[t] = if id == self.eos {
                [self.eos; 2]
            } else {
                [id, prev[0]]
            };
            self.token(id, &mut x)?;
            for k in 0..4 {
                put(&work.hidden, (t * 4 + k) * 2048, &x);
            }
            let hash = hashes(id, prev, self.multipliers);
            for (i, &(base, size)) in self.heads.iter().enumerate() {
                let index = (base + hash[i / 8] % size) as usize;
                self.keys.push(index);
            }
        }
        self.values.resize(self.keys.len() * 128, 0.);
        let table = self.table;
        self.cache
            .gather(&self.keys, &mut self.values, |index, dst| {
                decode_row(table, index, dst)
            })?;
        put(&work.ple, 0, &self.values);
        Ok(())
    }
}
fn hashes(id: u32, prev: [u32; 2], coeff: [u64; 3]) -> [u64; 2] {
    let two = (id as u64).wrapping_mul(coeff[0]) ^ (prev[0] as u64).wrapping_mul(coeff[1]);
    [two, two ^ (prev[1] as u64).wrapping_mul(coeff[2])]
}
