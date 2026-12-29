use super::{
    draft::proposals,
    state::HISTORY_ROWS,
    tree::{Paths, Tree},
    Prediction, Session, VOCAB,
};
use anyhow::{ensure, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyRows {
    Auto,
    All,
}
#[derive(Default, Clone, Copy, Debug)]
pub struct Verification {
    pub cycles: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub copied: usize,
    pub wide_copies: usize,
    pub delta_replays: usize,
    /// Batches containing siblings, and commits that skipped a physical row.
    pub trees: usize,
    pub redirects: usize,
}

// Match the suffix including the known anchor. Never copy beyond previously
// committed history, and don't scan an unbounded prompt on each decode step.
fn history(tokens: &[u32], anchor: u32, max: usize) -> Option<&[u32]> {
    // Require more evidence before spending a wider target pass. Fall back
    // to a short exact match when the long continuation isn't available.
    let taps = if max == HISTORY_ROWS - 1 { 12 } else { 5 };
    let end = tokens.len();
    if end < taps + 1 + max {
        return None;
    }
    let suffix = &tokens[end - taps..];
    let mut matches = tokens[end.saturating_sub(8192)..]
        .windows(taps + 1 + max)
        .rev()
        .filter(|s| s[taps] == anchor && s[..taps] == *suffix)
        .map(|s| &s[taps + 1..]);
    let candidate = matches.next()?;
    // Repeated labels, numbered items and code templates often disagree on
    // the next few tokens. A wide copy needs two agreeing continuations.
    if max == HISTORY_ROWS - 1 && candidate != matches.next()? {
        return None;
    }
    Some(candidate)
}

impl Session<'_> {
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
            long.or_else(|| history(&self.tokens, anchor, width - 1))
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
                draft.propose(p, b, &self.state, &self.output, pos as u32, anchor)
            })?;
            proposals(b, width - 1, anchor, mode, &stop)?
        };
        let wide = tree.ids.len() > self.state.slots;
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn commits_only_the_contiguous_confirmed_path() {
        let truth = [2, 3, 4, 5].map(|id| Prediction { id, logit: 0. });
        let path = |ids: &[u32], eos: u32| Tree::chain(1, ids).confirmed(&truth, |id| id == eos);
        assert_eq!(path(&[2, 3, 4], 0), [0, 1, 2, 3]);
        assert_eq!(path(&[2, 7, 4], 0), [0, 1]);
        assert_eq!(path(&[1, 3, 4], 0), [0]);
        assert_eq!(path(&[2, 3, 4], 3), [0, 1]);
    }
    #[test]
    fn wide_copies_require_two_agreeing_continuations() {
        let chunk: Vec<_> = (1..=27).collect();
        let mut tokens = chunk.clone();
        tokens.extend(&chunk[..12]);
        assert_eq!(history(&tokens, 13, HISTORY_ROWS - 1), None);
        tokens.extend(&chunk[12..]);
        tokens.extend(&chunk[..12]);
        assert_eq!(history(&tokens, 13, HISTORY_ROWS - 1), Some(&chunk[13..]));
        assert_eq!(history(&tokens, 42, HISTORY_ROWS - 1), None);
        tokens[26] = 99;
        assert_eq!(history(&tokens, 13, HISTORY_ROWS - 1), None);
        assert_eq!(history(&tokens, 13, 7), Some(&chunk[13..20]));
        tokens[26] = 27;
        tokens[0] = 99;
        assert_eq!(history(&tokens, 13, HISTORY_ROWS - 1), None);
    }

    #[test]
    fn copying_needs_anchor_and_fully_known_continuation() {
        let ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5];
        assert_eq!(history(&ids, 6, 3), Some(&[7, 8, 9][..]));
        assert_eq!(history(&ids, 5, 2), None);
        assert_eq!(history(&ids[..5], 6, 7), None);
    }
}
