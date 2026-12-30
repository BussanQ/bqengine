// SPDX-License-Identifier: Apache-2.0
//! Adapted from incoai/splash 1.9.3, runtime/metal/kernels/decode/sampling.metal
//! and runtime/model/{VerifyBudget,LookupProposals,StepCosts}. BQEngine runs
//! a single lane on the host with fixed priors and a maximum of eight rows.
//! See kernels/inkling/splash/{README.md,LICENSE,THIRD_PARTY_NOTICES}.

use super::{tree::Tree, VerifyRows};
use anyhow::{ensure, Result};

// VerifyBudget::kPrior and the one-lane shape in CostLine::seed. Linear
// interpolation at intermediate widths keeps scheduling deterministic.
const INTERCEPT: [f32; 7] = [0., -0.35, -0.8, -0.75, -0.75, -0.85, -0.45];
const COST: [f32; 8] = [0.60, 0.69, 0.77, 0.85, 0.8875, 0.925, 0.9625, 1.];

// LookupAcceptance::kPrior, restricted to the first seven positions and
// three kinds of agreement (top, other top-16, absent). The draft always runs.
#[rustfmt::skip]
const PRIOR: [[[f32;3];4];6] = [
    [[0.966, 0.214, 0.125], [0.973, 0.307, 0.232], [0.980, 0.516, 0.559], [0.979, 0.652, 0.732]],
    [[0.975, 0.249, 0.153], [0.980, 0.349, 0.276], [0.985, 0.564, 0.614], [0.984, 0.694, 0.775]],
    [[0.981, 0.307, 0.163], [0.985, 0.419, 0.292], [0.989, 0.634, 0.633], [0.988, 0.753, 0.789]],
    [[0.987, 0.327, 0.220], [0.990, 0.441, 0.374], [0.992, 0.655, 0.714], [0.992, 0.770, 0.844]],
    [[0.995, 0.648, 0.439], [0.996, 0.750, 0.624], [0.997, 0.878, 0.874], [0.997, 0.927, 0.937]],
    [[0.999, 0.955, 0.859], [1.000, 0.972, 0.928], [1.000, 0.988, 0.982], [1.000, 0.993, 0.992]],
];

/// Longest suffix of 3..=64 tokens that occurred earlier. On a tie prefer
/// the most recent occurrence. A match may overlap the current suffix.
fn lookup(history: &[u32]) -> (&[u32], usize) {
    let n = history.len();
    let mut best = 0;
    let mut start = n;
    for end in (3..n).rev() {
        if end <= best {
            break;
        }
        if history[end - 3..end] != history[n - 3..] {
            continue;
        }
        let mut len = 3;
        while len < end.min(64) && history[end - len - 1] == history[n - len - 1] {
            len += 1;
        }
        if len > best {
            best = len;
            start = end;
        }
        if best == 64 {
            break;
        }
    }
    (&history[start..], best)
}

#[derive(Clone, Copy)]
struct Entry {
    id: u32,
    parent: usize,
    depth: usize,
    rank: Option<usize>,
    mass: f32,
}

struct Lattice<'a> {
    ids: &'a [f32],
    scores: &'a [f32],
    copy: &'a [u32],
    matched: usize,
}

impl Lattice<'_> {
    fn id(&self, pos: usize, rank: usize) -> u32 {
        self.ids[32 * pos + 2 * rank].to_bits()
    }
    fn rate(&self, pos: usize, token: u32) -> f32 {
        let agree = if token == self.id(pos, 0) {
            0
        } else if (1..16).any(|i| self.id(pos, i) == token) {
            1
        } else {
            2
        };
        let length = (self.matched.ilog2() - 1) as usize;
        let depth = (usize::BITS - pos.leading_zeros()) as usize;
        PRIOR[length][depth][agree]
    }

    fn expand(&self, frontier: &mut Vec<Entry>, parent: usize, last: Entry, on_copy: bool) {
        let pos = last.depth;
        let copy = self.copy.get(pos).copied().filter(|_| on_copy);
        let mut reserved = copy.map_or(0., |id| self.rate(pos, id));
        let child = |id, rank, relative| Entry {
            id,
            parent,
            depth: pos + 1,
            rank,
            mass: last.mass * relative,
        };
        if let Some(rank) = last.rank {
            let offset = pos * 256 + rank * 16;
            let logits = &self.scores[offset..offset + 16];
            let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut weights: [f32; 16] = std::array::from_fn(|i| (logits[i] - peak).exp());
            let sum = weights.iter().sum::<f32>();
            let mut left = 1. - reserved;
            for _ in 0..4 {
                let r = (1..16).fold(0, |a, b| if weights[b] > weights[a] { b } else { a });
                if weights[r] == 0. {
                    break;
                }
                let id = self.id(pos, r);
                let q = (weights[r] / sum).clamp(1e-6, 1. - 1e-6);
                weights[r] = 0.;
                let z = 0.7 * (q / (1. - q)).ln() + INTERCEPT[pos];
                let joins = copy == Some(id);
                let cap = if joins { left + reserved } else { left };
                let own = (1. / (1. + (-z).exp())).min(cap);
                if joins {
                    left = cap - own.max(reserved);
                    reserved = 0.;
                } else {
                    left -= own;
                }
                frontier.push(child(id, Some(r), own));
            }
        }
        if let Some(id) = copy.filter(|_| pos == 0 || last.rank.is_none()) {
            frontier.push(child(id, None, self.rate(pos, id)));
        }
    }
}

// Contiguous ancestry lets a branch share its final KV pages. Visits are
// parent-first and children of one node retain descending estimated mass.
fn preorder(src: &Tree, dst: &mut Tree, row: usize) {
    let parent = dst.ids.len() - 1;
    for child in row + 1..src.ids.len() {
        if src.parents[child] == row {
            dst.ids.push(src.ids[child]);
            dst.parents.push(parent);
            preorder(src, dst, child);
        }
    }
}

pub fn select<const VOCAB: usize>(
    top: &[f32],
    scores: &[f32],
    history: &[u32],
    mode: VerifyRows,
    stop: impl Fn(u32) -> bool,
) -> Result<Tree> {
    let depth = top.len() / 32;
    ensure!(
        (1..=7).contains(&depth)
            && top.len() == 32 * depth
            && scores.len() == 256 * depth
            && !history.is_empty(),
        "invalid DFlash2 draft shape"
    );
    ensure!(
        top.as_chunks::<2>()
            .0
            .iter()
            .all(|x| x[0].to_bits() < VOCAB as u32 && x[1].is_finite())
            && scores.iter().all(|v| v.is_finite()),
        "invalid DFlash2 draft scores"
    );
    let anchor = history[history.len() - 1];
    let (copy, matched) = lookup(history);
    let lattice = Lattice {
        ids: top,
        scores,
        copy,
        matched,
    };
    let mut tree = Tree::chain(anchor, &[]);
    let mut frontier = Vec::with_capacity(5 * depth);
    let mut on_copy = [true; 8];
    lattice.expand(
        &mut frontier,
        0,
        Entry {
            id: anchor,
            parent: 0,
            depth: 0,
            rank: Some(0),
            mass: 1.,
        },
        true,
    );
    let mut expected = 1.;
    let mut best = 0.;
    let mut width = 1;
    while tree.ids.len() <= depth && !frontier.is_empty() {
        let k = (1..frontier.len()).fold(0, |i, j| {
            if frontier[j].mass > frontier[i].mass {
                j
            } else {
                i
            }
        });
        let edge = frontier.remove(k);
        if stop(edge.id) {
            continue;
        }
        // A lookup token may also be one of the draft's four children.
        // Merge the row, and expand each source once with its own estimate.
        let duplicate =
            (1..tree.ids.len()).find(|&i| tree.parents[i] == edge.parent && tree.ids[i] == edge.id);
        let row = duplicate.unwrap_or_else(|| {
            let row = tree.ids.len();
            tree.ids.push(edge.id);
            tree.parents.push(edge.parent);
            on_copy[row] = on_copy[edge.parent] && copy.get(edge.depth - 1) == Some(&edge.id);
            expected += edge.mass;
            let gain = expected / COST[row];
            if gain > best {
                best = gain;
                width = row + 1;
            }
            row
        });
        if edge.depth < depth {
            lattice.expand(&mut frontier, row, edge, on_copy[row]);
        }
    }
    if mode == VerifyRows::Auto {
        tree.ids.truncate(width);
        tree.parents.truncate(width);
    }
    let mut result = Tree::chain(anchor, &[]);
    preorder(&tree, &mut result, 0);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latest_longest_suffix_and_overlapping_copies() {
        assert_eq!(lookup(&[1, 2, 3]), (&[][..], 0));
        let history = [4, 1, 2, 3, 10, 4, 1, 2, 3, 11, 1, 2, 3, 12, 4, 1, 2, 3];
        assert_eq!(lookup(&history), (&history[9..], 4));
        let repeated = [10; 67];
        assert_eq!(lookup(&repeated), (&repeated[66..], 64));
    }

    #[test]
    fn merged_children_stay_unique_ordered_and_conditioned_on_their_parent() -> Result<()> {
        let mut top = [0.; 32 * 7];
        for (i, item) in top.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            item[0] = f32::from_bits(100 + i as u32);
        }
        let mut logits = [0.; 256 * 7];
        logits[3] = 9.;
        logits[1] = 8.6;
        logits[256 + 3 * 16 + 9] = 10.;
        logits[256 + 16 + 4] = 10.;
        let history = [8, 9, 10, 103, 125, 8, 9, 10];
        let tree = select::<200_058>(&top, &logits, &history, VerifyRows::All, |_| false)?;
        assert_eq!(tree.ids.len(), 8);
        assert_eq!(tree.ids[0], 10);
        for (parent, child) in [(10, 103), (10, 101), (103, 125), (101, 120)] {
            let hits = (1..tree.ids.len())
                .filter(|&k| tree.ids[tree.parents[k]] == parent && tree.ids[k] == child)
                .count();
            assert_eq!(hits, 1, "{parent} -> {child}: {:?}", tree.ids);
        }
        for (i, &parent) in tree.parents.iter().enumerate().skip(1) {
            assert!(parent < i);
        }
        let stopped = select::<200_058>(&top, &logits, &history, VerifyRows::All, |id| id == 103)?;
        assert!(!stopped.ids.contains(&103));
        let sparse = select::<200_058>(&top, &[0.; 256 * 7], &[4], VerifyRows::Auto, |_| false)?;
        assert!(sparse.ids.len() < 8);
        logits[0] = f32::NAN;
        assert!(select::<200_058>(&top, &logits, &history, VerifyRows::All, |_| false).is_err());
        Ok(())
    }
}
