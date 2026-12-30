//! Random draws are indexed by the confirmed target position, not by the
//! number of proposed rows. A rejection or a cache hit cannot advance the RNG.
use super::{gpu, state::HISTORY_ROWS, tree::Paths, Prediction, Session, Work, VOCAB};
use anyhow::{ensure, Result};

#[derive(Default, Clone, Copy)]
pub(super) struct Sampling {
    pub temperature: f32,
    pub seed: u64,
}
impl Sampling {
    pub(super) fn noise_params(self) -> [u32; 3] {
        [
            self.seed as u32,
            (self.seed >> 32) as u32,
            self.temperature.to_bits(),
        ]
    }

    fn uniform(self, pos: usize) -> f64 {
        let mut x = self
            .seed
            .wrapping_add((pos as u64).wrapping_mul(0x9e3779b97f4a7c15));
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn pick(self, pos: usize, values: &mut [f32], max: f32) -> usize {
        let mut sum = 0.;
        for v in values.iter_mut() {
            *v = ((*v - max) / self.temperature).exp();
            sum += *v as f64;
        }
        let mut cutoff = sum * self.uniform(pos);
        for (id, &v) in values.iter().enumerate() {
            cutoff -= v as f64;
            if cutoff < 0. {
                return id;
            }
        }
        values
            .iter()
            .rposition(|&v| v > 0.)
            .expect("positive softmax mass")
    }
}
impl Session<'_> {
    pub fn set_sampling(&mut self, temperature: f32, seed: u64) -> Result<()> {
        ensure!(
            temperature.is_finite() && (0.0..=100.).contains(&temperature),
            "invalid temperature"
        );
        ensure!(
            self.tokens.is_empty() && self.cache.is_none(),
            "configure sampling before the cache and first request"
        );
        self.sampling = Sampling { temperature, seed };
        Ok(())
    }
}

// Reuse the two reduction scratch buffers after rank_logits has finished.
// Greedy inference continues to read the argmax directly. Keep the original
// CPU selection for subnormal temperatures and ambiguous CDF boundaries.
pub(super) struct Draws {
    sampling: Sampling,
    positions: [usize; HISTORY_ROWS],
    count: usize,
}

impl Sampling {
    pub fn draws(self, pos: usize, first: usize, count: usize, paths: &Paths) -> Draws {
        let mut positions = [0; HISTORY_ROWS];
        for (i, position) in positions[..count].iter_mut().enumerate() {
            *position = pos + paths.depth(first + i) + 1;
        }
        Draws {
            sampling: self,
            positions,
            count,
        }
    }
}

pub(super) struct Scores<'a> {
    vocab: usize,
    logits: &'a crate::Buffer,
    top: &'a crate::Buffer,
    rank: &'a [crate::Buffer; 2],
}
impl<'a> From<&'a Work> for Scores<'a> {
    fn from(b: &'a Work) -> Self {
        Self {
            vocab: VOCAB,
            logits: b.logits(),
            top: &b.top,
            rank: &b.rank,
        }
    }
}
impl<'a> From<&'a super::inkling::Work> for Scores<'a> {
    fn from(b: &'a super::inkling::Work) -> Self {
        Self {
            vocab: super::inkling::VOCAB,
            logits: &b.logits,
            top: &b.top,
            rank: &b.rank,
        }
    }
}

impl Draws {
    fn on_gpu(&self) -> bool {
        self.sampling.temperature.is_normal() && self.count > 0
    }

    pub fn encode<'a>(&self, pass: &gpu::Pass<'_>, b: impl Into<Scores<'a>>) {
        if !self.on_gpu() {
            return;
        }
        let b = b.into();
        if pass.uses_inkling_tiles() || pass.uses_qwen_tiles() {
            let mut params = [0; HISTORY_ROWS + 4];
            params[..3].copy_from_slice(&self.sampling.noise_params());
            params[3] = b.vocab as u32;
            for (i, &pos) in self.positions[..self.count].iter().enumerate() {
                params[4 + i] = pos as u32;
            }
            pass.dispatch(
                "ink_race_partial",
                b.vocab.div_ceil(256),
                self.count,
                &[b.logits, b.top, &b.rank[0]],
                &params[..4 + self.count],
            );
            pass.dispatch(
                "ink_race_pick",
                1,
                self.count,
                &[b.logits, &b.rank[0], &b.rank[1]],
                &params[3..4],
            );
            return;
        }
        let mut params = [0; HISTORY_ROWS + 1];
        params[0] = self.sampling.temperature.to_bits();
        for i in 0..self.count {
            params[i + 1] = (self.sampling.uniform(self.positions[i]) as f32).to_bits();
        }
        pass.dispatch(
            "sample_mass",
            b.vocab.div_ceil(256),
            self.count,
            &[b.logits, b.top, &b.rank[0]],
            &params[..1],
        );
        pass.dispatch(
            "sample_token",
            1,
            self.count,
            &[b.logits, b.top, &b.rank[0], &b.rank[1]],
            &params[..=self.count],
        );
    }

    pub fn read<'a>(&self, b: impl Into<Scores<'a>>) -> Result<Vec<Prediction>> {
        let b = b.into();
        let mut pairs = [0.; 2 * HISTORY_ROWS];
        let result = if self.on_gpu() { &b.rank[1] } else { b.top };
        gpu::get(result, 0, &mut pairs[..2 * self.count]);
        let mut scratch = Vec::new();
        let mut preds = Vec::with_capacity(self.count);
        for (i, pair) in pairs[..2 * self.count]
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
        {
            let mut id = pair[0].to_bits() as usize;
            let mut logit = pair[1];
            let replay = self.on_gpu() && id == b.vocab;
            ensure!(
                (id < b.vocab || replay) && logit.is_finite(),
                "invalid target logit at position {}",
                self.positions[i] - 1
            );
            if replay || self.sampling.temperature.is_subnormal() {
                scratch.resize(b.vocab, 0.);
                gpu::get(b.logits, i * b.vocab, &mut scratch);
                id = self.sampling.pick(self.positions[i], &mut scratch, logit);
                gpu::get(b.logits, i * b.vocab + id, std::slice::from_mut(&mut logit));
            }
            preds.push(Prediction {
                id: id as u32,
                logit,
            });
        }
        Ok(preds)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sampling_is_independent_of_rejected_rows() {
        let s = Sampling {
            temperature: 0.7,
            seed: 71,
        };
        let pick = |i| s.pick(i, &mut [1000., 999., 999.9, -9000.], 1000.);
        let batch = (0..20).map(pick).collect::<Vec<_>>();
        assert_eq!(&batch[7..], (7..20).map(pick).collect::<Vec<_>>());
        assert!(batch.contains(&0) && batch.contains(&2) && !batch.contains(&3));
        assert_ne!(s.uniform(17), s.uniform(18));
    }

    #[test]
    fn metal_cdf_matches_full_vocabulary_reference_across_widths() -> Result<()> {
        let gpu = gpu::Gpu::new(super::super::KvFormat::Bf16)?;
        let work = Work::new(&gpu, 16)?;
        let paths = Paths::new(&[0, 0, 0, 1, 2, 4, 3, 1]);
        let mut values = vec![-90.; 8 * VOCAB];
        for (i, row) in values.as_chunks_mut::<VOCAB>().0.iter_mut().enumerate() {
            // Exercise all hierarchy levels, including the final 970th block.
            for k in 0..129 {
                let index = (k * 7901 + 11 * i + 197) % VOCAB;
                row[index] = ((k * 43 + i * 31) % 127) as f32 * 0.03;
            }
            row[VOCAB - 1] = 4.0;
            row[0] = 3.7;
        }
        gpu::put(work.logits(), 0, &values);
        for (count, temperature, seed) in [
            (1, 0.65, 71),
            (2, 1., 42),
            (5, 0.2, 9),
            (8, 0.9, 29),
            (8, 100., 17),
            (3, f32::from_bits(1), 3),
        ] {
            let sampling = Sampling { temperature, seed };
            let draws = sampling.draws(2049, 0, count, &paths);
            gpu.execute(count, |p| {
                p.rank(&work, count, 1);
                draws.encode(p, &work);
            })?;
            let predictions = draws.read(&work)?;
            if temperature == 0.9 {
                let mut raw = [0.; 16];
                gpu::get(&work.rank[1], 0, &mut raw);
                assert!(
                    raw.as_chunks::<2>()
                        .0
                        .iter()
                        .all(|pair| pair[0].to_bits() < VOCAB as u32),
                    "expected well separated draws to run on the GPU"
                );
            }
            for (i, pred) in predictions.iter().enumerate() {
                let row = &values[i * VOCAB..(i + 1) * VOCAB];
                let expected = sampling.pick(2050 + paths.depth(i), &mut row.to_vec(), 4.);
                assert_eq!(
                    (pred.id as usize, pred.logit),
                    (expected, row[expected]),
                    "temperature {temperature}, row {i}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn near_boundary_draw_replays_without_hiding_nonfinite_logits() -> Result<()> {
        let gpu = gpu::Gpu::new(super::super::KvFormat::Fp32)?;
        let work = Work::new(&gpu, 16)?;
        let mut row = vec![-100.; VOCAB];
        row[17] = 1.;
        row[VOCAB - 1] = 1.;
        gpu::put(work.logits(), 0, &row);
        // The first draw is within one double-precision rounding unit of zero.
        let sampling = Sampling {
            temperature: 1.,
            seed: 0u64.wrapping_sub(0x9e3779b97f4a7c15),
        };
        let draws = sampling.draws(0, 0, 1, &Paths::default());
        let run = || {
            gpu.execute(1, |p| {
                p.rank(&work, 1, 1);
                draws.encode(p, &work);
            })
        };
        run()?;
        let mut result = [0.; 2];
        gpu::get(&work.rank[1], 0, &mut result);
        assert_eq!(result[0].to_bits(), VOCAB as u32);
        assert_eq!(draws.read(&work)?[0].id, 17);
        gpu::put(work.logits(), 1234, &[f32::NAN]);
        run()?;
        assert!(draws.read(&work).is_err());
        Ok(())
    }
}
