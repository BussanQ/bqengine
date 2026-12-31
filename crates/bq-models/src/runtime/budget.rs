// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 model/VerifyBudget and StepCosts.
//! Rank prospective verification rows by the expected number of tokens
//! retained per millisecond. Sampled and greedy requests learn separately.
mod stream;
mod table;
use super::{device::Selection, lookup::RatesTable, request::Lane};
use crate::{
    abi::SplashTreeRow,
    ops::{Calibration, Draft},
    state::VERIFY,
};
use std::collections::{BTreeMap, VecDeque};

#[derive(Default)]
pub(super) struct Chances {
    draft: Vec<f32>,
    joined: Vec<f32>,
}
pub(super) struct Chain {
    pub tokens: Vec<u32>,
    pub rates: Vec<[f32; 4]>,
    pub chances: Vec<f32>,
    pub forced: bool,
    pub depth: usize,
    pub replaced: usize,
    pub calibration: Calibration,
}

#[derive(Default)]
pub(super) struct Budget {
    pub auto: bool,
    pub streaming: bool,
    pub stream_limit: usize,
    lines: BTreeMap<(usize, bool), stream::Line>,
    rates: RatesTable,
    fits: [Fit; 2],
    cycles: [u64; 2],
    history: HistoryCost,
    pub(super) costs: table::Tables,
}

pub(super) struct Cycle {
    pub width: usize,
    pub profiles: [bool; 2],
    pub planned: usize,
    pub rows: usize,
    pub cap: usize,
    pub passes: f64,
    pub neural: bool,
    pub constrained: bool,
    pub tokens: usize,
    pub ms: f64,
}

impl Budget {
    /// Greedy continuations of a repeated prompt give correlated labels.
    /// Start a new group with the original ranking, keeping device timings
    /// and the separately learned distribution of sampled choices.
    pub fn begin_group(&mut self) {
        if self.auto && !self.streaming {
            self.rates.clear_greedy();
            self.fits[0].labels.clear();
            self.fits[0].model = Calibration::default();
        }
    }

    pub fn chain(&self, l: &Lane) -> Chain {
        let policy = l.policy();
        let samples = policy.samples();
        let mut depth = if self.auto {
            l.remaining().min(VERIFY) - 1
        } else {
            VERIFY - 1
        };
        if let Some(cut) = policy.cutoff.filter(|c| c.row > 0) {
            depth = depth.min(cut.row);
        }
        let close = l.forced_close();
        let replaced = close.len().min(VERIFY - 1);
        let forced = !close.is_empty() || !l.grammar.is_empty();
        let ids = if !close.is_empty() {
            close
        } else if forced {
            &l.grammar
        } else {
            l.lookup.copy(&l.job().prompt, depth)
        };
        let tokens = ids[..ids.len().min(depth)].to_vec();
        let rates: Vec<_> = (0..tokens.len())
            .map(|i| {
                if forced {
                    [1.; 4]
                } else {
                    self.rates.rates(samples, l.lookup.length, i)
                }
            })
            .collect();
        let mut chance = 1.;
        let chances = rates
            .iter()
            .zip(&tokens)
            .map(|(rate, token)| {
                if !forced && l.job().ignore_eos && l.state.geom.model.stops().contains(token) {
                    chance = 0.;
                }
                chance *= rate[3];
                chance
            })
            .collect();
        Chain {
            tokens,
            chances,
            rates,
            forced,
            depth,
            replaced,
            calibration: self.fits[samples as usize].model,
        }
    }
    /// A forced grammar suffix or a highly predictable copy is
    /// sufficient when it covers the entire verification step. A mixed
    /// batch still needs one neural pass for every lane.
    pub fn drafts(
        &self,
        active: &[Lane],
        ids: &[usize],
        chains: &[Chain],
        rows: usize,
        cap: usize,
    ) -> (bool, bool) {
        let most = cap.min(rows - ids.len() + 1);
        let neural = chains.iter().any(|c| {
            let available = if c.forced { c.tokens.len() } else { c.depth };
            !sure(&c.chances, most.min(1 + available))
        });
        let ahead = ids.iter().any(|&id| {
            let l = &active[id];
            if l.remaining() <= 5 || l.job().constrained {
                return false;
            }
            let kept = most.min(l.remaining());
            let end = kept + VERIFY - 1;
            let copy = l.lookup.copy(&l.job().prompt, end);
            if copy.len() < end {
                return true;
            }
            let policy = l.policy();
            let mut chance = 1.;
            for (i, id) in copy[kept..].iter().enumerate() {
                if l.job().ignore_eos && l.state.geom.model.stops().contains(id) {
                    return true;
                }
                chance *= self
                    .rates
                    .rates(policy.samples(), l.lookup.length + kept, i)[3];
                if chance < 0.9 {
                    return true;
                }
            }
            false
        });
        (neural, ahead)
    }
    pub fn choose(
        &self,
        active: &[Lane],
        ids: &[usize],
        chains: &[Chain],
        cycle_bound_ms: f64,
    ) -> (usize, usize, f32) {
        let width = ids.len();
        let block = |cap| {
            chains
                .iter()
                .map(|c| 1 + if c.forced { c.tokens.len() } else { c.depth }.min(cap - 1))
                .sum::<usize>()
                .min(if self.auto && self.streaming {
                    self.stream_limit
                } else {
                    512
                })
        };
        if !self.auto {
            return (block(8), 8, 0.);
        }
        let streamed = self.streaming;
        let constrained = ids.iter().any(|&id| active[id].job().constrained);
        let floor = if streamed {
            let seed = stream::Line::default();
            self.lines
                .get(&(width, constrained))
                .unwrap_or(&seed)
                .floor(width)
        } else {
            0.
        };
        if streamed && floor <= 0. {
            return (block(8), 8, 0.);
        }
        let mut curves = Vec::with_capacity(width);
        for (&i, c) in ids.iter().zip(chains) {
            let mut x = c.chances.clone();
            if !c.forced {
                let l = &active[i];
                if let Some(chances) = &l.chances {
                    if x.is_empty() {
                        x.extend(&chances.joined);
                    }
                    x.extend(&chances.draft);
                } else {
                    x.extend([1.; 7]);
                }
            }
            x.sort_unstable_by(|a, b| b.total_cmp(a));
            x.truncate(c.depth);
            curves.push(x);
        }
        if streamed {
            let mut cap = 8;
            let mut passed = width;
            for curve in &curves {
                let take = curve.iter().take_while(|&&p| p >= floor).count();
                if take >= 8 {
                    cap = 16;
                }
                passed += take;
            }
            let class = if passed <= 64 {
                8
            } else if passed <= 128 {
                32
            } else {
                64
            };
            return (
                block(cap).min(passed.max(8).next_multiple_of(class)),
                cap,
                floor,
            );
        }
        let Some(basis) = self.costs.basis(width) else {
            return (block(8), 8, 0.);
        };
        let history: Vec<_> = ids
            .iter()
            .map(|&id| active[id].pos as f64 / 1000.)
            .collect();
        let (rows, cap) = priced_rows(
            &curves,
            &history,
            self.history.ms,
            basis.limit(),
            cycle_bound_ms,
            |n, c| basis.price(n, c),
        );
        (rows, cap, 0.)
    }

    pub fn record(&mut self, cycle: Cycle) {
        if !self.auto {
            return;
        }
        // The selector can fill fewer rows than planned. Its labels
        // still count towards a refit, even when we cannot price the
        // pass. Fixed verification must never teach the scheduler.
        let Cycle {
            width,
            profiles,
            planned,
            rows: n,
            cap,
            passes,
            ms,
            tokens,
            constrained,
            neural,
        } = cycle;
        // A mixed batch advances each profile once, irrespective of
        // batch width. Greedy traffic cannot trigger a sampler refit.
        for (i, present) in profiles.into_iter().enumerate() {
            if present {
                self.cycles[i] += 1;
                if self.cycles[i].is_multiple_of(64) {
                    self.fits[i].refit();
                }
            }
        }
        if !neural || ms <= 0. || !ms.is_finite() {
            return;
        }
        if self.streaming {
            self.lines
                .entry((width, constrained))
                .or_default()
                .record(width, n, tokens, ms);
        } else if !constrained && planned == n {
            if let Some(base) = self.costs.measured(width, n, cap) {
                self.history.observe(base, passes, ms);
            }
        }
    }

    pub fn observe(
        &mut self,
        l: &mut Lane,
        d: &Draft,
        c: &Chain,
        result: &Selection,
        block: usize,
        profiles: &mut [bool; 2],
    ) {
        if !self.auto || c.forced {
            return;
        }
        let policy = l.policy();
        let sampled = policy.samples();
        profiles[sampled as usize] = true;
        let i = result.lane;
        let selected = &result.ids[..result.kept];
        let verified = result.rows;
        let own = policy.cutoff.map_or(selected.len(), |cut| cut.row);
        let n = (d.sizes.get::<u32>(i) as usize).min(VERIFY);
        let mut place = [usize::MAX; VERIFY];
        place[0] = 0;
        let (mut parent, mut depth) = (0, 0);
        let mut labels = Vec::new();
        let mut chances = Chances::default();
        let mut saw = false;
        for j in 1..n {
            let row = i * VERIFY + j;
            let id = d.tree_tokens.get::<u32>(row);
            let prev = d.trees.get::<SplashTreeRow>(row).parent as usize;
            if prev >= j {
                break;
            }
            let chained = prev == parent && c.tokens.get(depth) == Some(&id);
            let prob = d.tree_scores.get::<f32>(2 * row);
            let score = d.tree_scores.get::<f32>(2 * row + 1);
            let valid = (0.0..=1.0).contains(&prob);
            if valid {
                saw |= prev == 0;
                if chained {
                    chances.joined.push(score);
                } else {
                    chances.draft.push(score);
                }
            }
            let at = place[prev];
            if at < selected.len() {
                let accepted = id == selected[at];
                if accepted {
                    place[j] = at + 1;
                }
                if valid {
                    self.fits[sampled as usize].proposal(
                        at,
                        own,
                        accepted,
                        prob,
                        d.caps.get::<f32>(row),
                    );
                }
                if chained && j < verified && !l.job().constrained {
                    let mut kind = 3;
                    if depth + 1 < block {
                        let first = (i * (block - 1) + depth) * 16;
                        kind = if d.candidates.get::<u32>(first) == id {
                            0
                        } else if (1..16).any(|k| d.candidates.get::<u32>(first + k) == id) {
                            1
                        } else {
                            2
                        };
                    }
                    labels.push((kind, accepted));
                }
            }
            if chained {
                parent = j;
                depth += 1;
            }
        }
        if saw {
            chances.joined.sort_by(|a, b| b.total_cmp(a));
            chances.draft.sort_by(|a, b| b.total_cmp(a));
            l.chances = Some(chances);
        }
        self.rates.observe(sampled, l.lookup.length, &labels);
    }
}

// Each additional row goes to the highest remaining marginal probability.
// Account for the second pass over a lane's history as its ninth row is added.
fn priced_rows(
    curves: &[Vec<f32>],
    history: &[f64],
    price_per_pass: f64,
    limit: usize,
    cycle_bound_ms: f64,
    price: impl Fn(usize, usize) -> f64,
) -> (usize, usize) {
    let width = curves.len();
    let mut held = vec![1; width];
    let mut expected = width as f64;
    let mut cap = 8;
    let mut best = (width, cap);
    let mut passes = history.iter().sum::<f64>();
    let mut rate = expected / (price(width, cap) + price_per_pass * passes);
    for rows in width + 1..=limit.min(width * VERIFY).min(512) {
        let Some((i, &chance)) = curves
            .iter()
            .enumerate()
            .filter_map(|(i, c)| Some((i, c.get(held[i] - 1)?)))
            .max_by(|(ia, a), (ib, b)| {
                a.total_cmp(b)
                    .then_with(|| held[*ib].cmp(&held[*ia]))
                    .then_with(|| ib.cmp(ia))
            })
        else {
            break;
        };
        held[i] += 1;
        if held[i] == 9 {
            cap = 16;
            passes += history[i];
        }
        expected += f64::from(chance.clamp(0., 1.));
        let cost = price(rows, cap) + price_per_pass * passes;
        let speed = expected / cost;
        if cost <= cycle_bound_ms && speed > rate {
            best = (rows, cap);
            rate = speed;
        }
    }
    best
}
fn sure(chances: &[f32], rows: usize) -> bool {
    chances
        .get(rows.max(2) - 2)
        .is_some_and(|&chance| chance >= 0.9)
}

fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-6, 1. - 1e-6);
    (p / (1. - p)).ln()
}

#[derive(Default)]
struct Fit {
    model: Calibration,
    labels: VecDeque<Label>,
}
struct Label {
    at: usize,
    hit: f64,
    x: f64,
    cap: f64,
}
fn coefficients(model: Calibration) -> [f64; 8] {
    std::array::from_fn(|i| {
        if i == 0 {
            model.slope as f64
        } else {
            model.bias[i - 1] as f64
        }
    })
}
impl Fit {
    fn proposal(&mut self, at: usize, own: usize, accepted: bool, prob: f32, cap: f32) {
        // A thinking cutoff forces the closing marker. Only the model's
        // own choices give evidence about the draft probabilities.
        if at >= own || !(0.0..=1.).contains(&cap) {
            return;
        }
        if self.labels.len() == 4096 {
            self.labels.pop_front();
        }
        self.labels.push_back(Label {
            at: at.min(6) + 1,
            hit: f64::from(accepted),
            x: logit(prob as f64) as f32 as f64,
            cap: if cap < 1. {
                logit(cap as f64)
            } else {
                f64::INFINITY
            },
        });
    }

    // The slope is shared. Each observation touches just one intercept.
    // Eliminate the seven diagonal terms before solving the slope.
    fn refit(&mut self) {
        if self.labels.is_empty() {
            return;
        }
        let prior = coefficients(Calibration::default());
        let precision = [50., 4., 4., 4., 4., 4., 4., 4.];
        let mut x = coefficients(self.model);
        let cost = |x: [f64; 8]| {
            let penalty: f64 = (0..8)
                .map(|i| 0.5 * precision[i] * (x[i] - prior[i]).powi(2))
                .sum();
            penalty
                + self
                    .labels
                    .iter()
                    .map(|l| {
                        let z = (x[0] * l.x + x[l.at]).min(l.cap) * (1. - 2. * l.hit);
                        z.max(0.) + (-z.abs()).exp().ln_1p()
                    })
                    .sum::<f64>()
        };
        for _ in 0..16 {
            let mut diag = precision;
            let mut cross = [0.; 8];
            let mut grad: [f64; 8] = std::array::from_fn(|i| precision[i] * (x[i] - prior[i]));
            for l in &self.labels {
                let z = x[0] * l.x + x[l.at];
                if z > l.cap {
                    continue;
                }
                let p = 1. / (1. + (-z).exp());
                let w = p * (1. - p);
                grad[0] += (p - l.hit) * l.x;
                grad[l.at] += p - l.hit;
                diag[0] += w * l.x * l.x;
                diag[l.at] += w;
                cross[l.at] += w * l.x;
            }
            for j in 1..8 {
                diag[0] -= cross[j] * cross[j] / diag[j];
                grad[0] -= cross[j] * grad[j] / diag[j];
            }
            let slope = grad[0] / diag[0];
            let delta: [f64; 8] = std::array::from_fn(|j| (grad[j] - slope * cross[j]) / diag[j]);
            let previous = cost(x);
            let Some(step) = (0..30)
                .map(|i| 2f64.powi(-i))
                .find(|s| cost(std::array::from_fn(|j| x[j] - s * delta[j])) <= previous)
            else {
                break;
            };
            for j in 0..8 {
                x[j] -= step * delta[j];
            }
            if delta.iter().all(|v| v.abs() * step < 1e-9) {
                break;
            }
        }
        self.model = Calibration {
            slope: x[0] as f32,
            bias: std::array::from_fn(|i| x[i + 1] as f32),
        };
    }
}

/// Discount older timing pairs by 1/64 each cycle. A stall contributes
/// at most twice the predicted time, while a genuine long history can
/// still teach the planner its incremental cost.
#[derive(Default)]
struct HistoryCost {
    ms: f64,
    excess: f64,
    squares: f64,
}
impl HistoryCost {
    fn observe(&mut self, base: f64, passes: f64, wall: f64) {
        let counted = wall.min(2. * (base + self.ms * passes));
        let discount = 63. / 64.;
        self.excess = discount * self.excess + passes * (counted - base);
        self.squares = discount * self.squares + passes * passes;
        if self.squares > 0. {
            self.ms = (self.excess / self.squares).max(0.);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn priced_rows_uses_best_rate_even_within_five_percent_and_obeys_latency_bound() {
        let select = |bound, history_rate| {
            priced_rows(&[vec![1.; 8]], &[1.], history_rate, 9, bound, |n, _| {
                if n <= 8 {
                    8.
                } else {
                    8.8
                }
            })
        };
        assert_eq!(select(500., 0.), (9, 16));
        assert_eq!(select(8., 0.), (8, 8));
        assert_eq!(select(500., 1.), (8, 8));
        assert_eq!(select(1., 0.), (1, 8));
    }
    #[test]
    fn ignore_forced_end_and_invalid_caps_when_fitting() {
        let mut fit = Fit::default();
        fit.proposal(1, 2, true, 0.5, 1.);
        fit.proposal(2, 2, false, 0.5, 1.);
        fit.proposal(0, 0, true, 0.5, 1.);
        fit.proposal(1, 2, false, 0.5, f32::NAN);
        assert_eq!(fit.labels.len(), 1);
        assert_eq!(fit.labels[0].at, 2);
        assert_eq!(fit.labels[0].hit, 1.);
    }

    #[test]
    fn incomplete_tree_has_labels_but_no_resident_timing_sample() {
        let mut budget = Budget::default();
        budget.costs.seed(1, 3, 8, false, 10.);
        let cycle = |planned| Cycle {
            width: 1,
            profiles: [true, false],
            planned,
            rows: 3,
            cap: 8,
            passes: 1.,
            tokens: 2,
            neural: true,
            constrained: false,
            ms: 14.,
        };
        budget.record(cycle(3));
        assert_eq!(budget.cycles, [0, 0]);
        budget.auto = true;
        budget.fits[0].proposal(0, 1, true, 0.5, 1.);
        budget.fits[1].proposal(0, 1, true, 0.5, 1.);
        for _ in 0..64 {
            budget.record(cycle(8));
        }
        assert!(budget.fits[0].model.bias[0] > 0.);
        assert_eq!(budget.fits[1].model.bias[0], 0.);
        assert_eq!(budget.cycles, [64, 0]);
        assert_eq!(budget.history.ms, 0.);
        budget.record(Cycle {
            profiles: [true, true],
            ..cycle(3)
        });
        assert_eq!(budget.cycles, [65, 1]);
        assert_eq!(budget.history.ms, 4.);
    }

    #[test]
    fn independent_groups_keep_sampling_and_device_history() {
        let mut budget = Budget {
            auto: true,
            ..Default::default()
        };
        let original = budget.rates.rates(false, 4, 0);
        for sampled in [false, true] {
            budget.rates.observe(sampled, 4, &[(1, true)]);
            let fit = &mut budget.fits[sampled as usize];
            fit.proposal(0, 1, true, 0.5, 1.);
            fit.refit();
            assert!(fit.model.bias[0] > 0.);
            assert_ne!(budget.rates.rates(sampled, 4, 0), original);
        }
        budget.history.observe(10., 1., 13.);
        budget.begin_group();
        assert!(budget.fits[0].labels.is_empty());
        assert_eq!(budget.fits[0].model.bias[0], 0.);
        assert!(budget.fits[1].model.bias[0] > 0.);
        assert_eq!(budget.rates.rates(false, 4, 0), original);
        assert_ne!(budget.rates.rates(true, 4, 0), original);
        assert_eq!(budget.history.ms, 3.);
    }

    #[test]
    fn copy_must_cover_all_proposals() {
        assert!(!sure(&[], 1));
        assert!(sure(&[1.], 2));
        assert!(!sure(&[1.; 6], 8));
        assert!(sure(&[0.9; 7], 8));
        assert!(!sure(&[0.899; 7], 8));
    }
}
