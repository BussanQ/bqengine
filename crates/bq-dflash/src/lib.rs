//! Host-side DFlash2 proposals, history copies, verification and acceptance.
//! The target model owns the actual GPU buffers and commits the chosen rows.
pub mod selector;
pub mod tree;
pub use tree::{Paths, Tree};

pub const SLOTS: usize = 8;
pub const HISTORY_ROWS: usize = 2 * SLOTS - 1;

#[derive(Clone, Copy, Debug)]
pub struct Prediction {
    pub id: u32,
    pub logit: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyRows {
    Auto,
    All,
}
#[derive(Default, Clone, Copy, Debug)]
pub struct Verification {
    /// Target batches that checked a draft or a copied continuation.
    pub cycles: usize,
    /// Target-only decode calls. Includes a final token that needs no
    /// proposal. Prefill and DeltaNet-only rollback are not decode calls.
    pub target_only_steps: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub copied: usize,
    pub wide_copies: usize,
    pub delta_replays: usize,
    /// Batches containing siblings, and commits that skipped a physical row.
    pub trees: usize,
    pub redirects: usize,
}
impl Verification {
    pub fn target_passes(&self) -> usize {
        self.cycles + self.target_only_steps
    }
}

// Match the suffix including the known anchor. Never copy beyond previously
// committed history, and don't scan an unbounded prompt on each decode step.
pub fn history(tokens: &[u32], anchor: u32, max: usize) -> Option<&[u32]> {
    // Require more evidence before spending a wider target pass. Fall back
    // to a short exact match when the long continuation isn't available.
    let taps = if max == HISTORY_ROWS - 1 { 12 } else { 5 };
    if max >= HISTORY_ROWS {
        return None;
    }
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
