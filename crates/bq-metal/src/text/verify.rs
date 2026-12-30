use super::{
    draft::proposals,
    state::HISTORY_ROWS,
    tree::{Paths, Tree},
    Prediction, Session, VOCAB,
};
use anyhow::{ensure, Result};

use bq_dflash::{history, Verification, VerifyRows};

impl Session<'_> {
    /// A 15-row history match spans two eight-row register tiles. Verify
    /// the boundary token before starting the second tile. Rejection or
    /// EOS in either tile leaves only the confirmed path on the tape.
    fn verify_copy(&mut self, ids: &[u32], stop: &impl Fn(u32) -> bool) -> Result<Vec<Prediction>> {
        let mut confirmed = Vec::with_capacity(ids.len());
        for part in ids.chunks(super::state::SLOTS) {
            let pos = self.tokens.len();
            let truth = self.forward(
                part,
                part.len(),
                &Paths::default(),
                super::Phase::Decode,
                true,
            )?;
            self.stats.cycles += 1;
            self.stats.proposed += part.len() - 1;
            let mut done = false;
            let mut count = 0;
            for (i, prediction) in truth.into_iter().enumerate() {
                count = i + 1;
                confirmed.push(prediction);
                let Some(next) = ids.get(confirmed.len()) else {
                    break;
                };
                if i + 1 == part.len() {
                    self.stats.proposed += 1;
                }
                if stop(prediction.id) || prediction.id != *next {
                    done = true;
                    break;
                }
                self.stats.accepted += 1;
            }
            let path: [usize; super::state::SLOTS] = std::array::from_fn(|i| i);
            self.state.commit(pos, &path[..count]);
            self.tokens.extend_from_slice(&part[..count]);
            if done {
                break;
            }
        }
        Ok(confirmed)
    }
    pub fn verification(&self) -> Verification {
        self.stats
    }
    /// `anchor` is already a confirmed target output. Return only new target
    /// outputs. The last one is the next anchor (or EOS), not yet in the KV.
    pub fn advance(
        &mut self,
        anchor: u32,
        remaining: usize,
        mode: VerifyRows,
        stop: impl Fn(u32) -> bool,
    ) -> Result<Vec<Prediction>> {
        let pos = self.tokens.len();
        ensure!(
            anchor < VOCAB as u32 && remaining > 0 && remaining <= self.capacity - pos,
            "invalid anchor or decode budget"
        );
        let Some(draft) = self.draft.as_ref().filter(|_| remaining > 1) else {
            let truth =
                self.forward(&[anchor], 1, &Paths::default(), super::Phase::Decode, true)?;
            self.stats.target_only_steps += 1;
            self.tokens.push(anchor);
            return Ok(truth);
        };
        let width = remaining.min(8);
        let copy = if mode == VerifyRows::Auto {
            let long = if remaining >= HISTORY_ROWS && self.sampling.temperature == 0. {
                history(&self.tokens, anchor, HISTORY_ROWS - 1)
            } else {
                None
            };
            if self.gpu.qwen_tiles() {
                // For ordinary matches the packed selector merges lookup
                // edges and neural proposals. Keep the long-copy shortcut.
                long
            } else {
                long.or_else(|| history(&self.tokens, anchor, width - 1))
            }
        } else {
            None
        };
        let tree = if let Some(copied) = copy {
            self.stats.copied += copied.len();
            Tree::chain(anchor, copied)
        } else {
            let b = &self.work;
            self.emb.noise(anchor, width, b)?;
            self.gpu.execute(width, |p| {
                draft.propose(p, b, &self.state, &self.output, &self.tokens, anchor);
                if p.uses_qwen_tiles() && self.sampling.temperature.is_normal() {
                    let [low, high, temp] = self.sampling.noise_params();
                    p.dispatch(
                        "ink_tree_noise",
                        16,
                        width - 1,
                        &[&b.top, &b.scratch],
                        &[low, high, temp, pos as u32 + 1],
                    );
                }
            })?;
            if self.gpu.qwen_tiles() {
                self.tokens.push(anchor);
                let result = proposals(b, width - 1, anchor, mode, &stop, Some(&self.tokens));
                self.tokens.pop();
                result?
            } else {
                proposals(b, width - 1, anchor, mode, &stop, None)?
            }
        };
        let wide = tree.ids.len() > self.state.slots;
        if wide && self.gpu.qwen_tiles() {
            self.stats.wide_copies += 1;
            return self.verify_copy(&tree.ids, &stop);
        }
        // Wide copies are chains, so they never use the eight-node packed tree.
        let paths = if wide {
            Paths::default()
        } else {
            Paths::new(&tree.parents)
        };
        let truth = self.forward(
            &tree.ids,
            tree.ids.len(),
            &paths,
            super::Phase::Decode,
            true,
        )?;
        let confirmed = tree.confirmed(&truth, stop);
        if wide {
            self.stats.wide_copies += 1;
            if confirmed.len() <= self.state.slots {
                self.gpu.execute(confirmed.len(), |p| {
                    for layer in &self.layers {
                        layer.replay_delta(p, &self.work, &self.state, pos as u32);
                    }
                })?;
                self.stats.delta_replays += 1;
            }
        }
        self.stats.cycles += 1;
        self.stats.proposed += tree.ids.len() - 1;
        self.stats.accepted += confirmed.len() - 1;
        self.stats.trees += usize::from(paths.0[0] != 0);
        self.stats.redirects += usize::from(confirmed.last() != Some(&(confirmed.len() - 1)));
        self.state.commit(pos, &confirmed);
        self.tokens.extend(confirmed.iter().map(|&i| tree.ids[i]));
        Ok(confirmed.into_iter().map(|i| truth[i]).collect())
    }
}
