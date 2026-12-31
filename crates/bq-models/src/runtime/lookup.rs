// SPDX-License-Identifier: Apache-2.0
// Prior trained for Splash 1.9.3, model/LookupProposals.
//! Index occurrences of the last three tokens. Walking their predecessors
//! backwards yields the longest suffix match and breaks ties by recency.
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct Lookup {
    last: HashMap<[u32; 3], u32>,
    earlier: Vec<u32>,
    pub length: usize,
    start: usize,
}
impl Lookup {
    pub fn append(&mut self, tokens: &[u32]) {
        let n = tokens.len();
        for end in self.earlier.len()..n {
            let prev = if end >= 2 {
                self.last
                    .insert([tokens[end - 2], tokens[end - 1], tokens[end]], end as u32)
            } else {
                None
            };
            self.earlier.push(prev.unwrap_or(u32::MAX));
        }
        self.length = 0;
        if n < 4 {
            return;
        }
        let mut end = self.earlier[n - 1] as usize;
        while end < n {
            if end < self.length {
                break;
            }
            let mut k = 3;
            while k < 64 && k <= end && tokens[end - k] == tokens[n - 1 - k] {
                k += 1;
            }
            if k > self.length {
                self.length = k;
                self.start = end + 1;
                if k == 64 {
                    break;
                }
            }
            end = self.earlier[end] as usize;
        }
    }

    pub fn copy<'a>(&self, history: &'a [u32], depth: usize) -> &'a [u32] {
        if self.length == 0 {
            return &[];
        }
        &history[self.start..(self.start + depth).min(history.len())]
    }
}

type Rates = [[[f32; 4]; 6]; 6];
const PRIOR: Rates = [
    [
        [0.966, 0.214, 0.125, 0.648],
        [0.973, 0.307, 0.232, 0.709],
        [0.980, 0.516, 0.559, 0.787],
        [0.979, 0.652, 0.732, 0.830],
        [0.973, 0.569, 0.551, 0.856],
        [0.979, 0.634, 0.617, 0.911],
    ],
    [
        [0.975, 0.249, 0.153, 0.749],
        [0.980, 0.349, 0.276, 0.798],
        [0.985, 0.564, 0.614, 0.857],
        [0.984, 0.694, 0.775, 0.888],
        [0.980, 0.616, 0.607, 0.906],
        [0.984, 0.678, 0.670, 0.943],
    ],
    [
        [0.981, 0.307, 0.163, 0.812],
        [0.985, 0.419, 0.292, 0.851],
        [0.989, 0.634, 0.633, 0.897],
        [0.988, 0.753, 0.789, 0.920],
        [0.985, 0.682, 0.626, 0.933],
        [0.989, 0.738, 0.688, 0.960],
    ],
    [
        [0.987, 0.327, 0.220, 0.867],
        [0.990, 0.441, 0.374, 0.896],
        [0.992, 0.655, 0.714, 0.929],
        [0.992, 0.770, 0.844, 0.946],
        [0.990, 0.702, 0.708, 0.955],
        [0.992, 0.756, 0.761, 0.973],
    ],
    [
        [0.995, 0.648, 0.439, 0.935],
        [0.996, 0.750, 0.624, 0.950],
        [0.997, 0.878, 0.874, 0.967],
        [0.997, 0.927, 0.937, 0.975],
        [0.996, 0.899, 0.871, 0.979],
        [0.997, 0.921, 0.898, 0.988],
    ],
    [
        [0.999, 0.955, 0.859, 0.993],
        [1.000, 0.972, 0.928, 0.995],
        [1.000, 0.988, 0.982, 0.997],
        [1.000, 0.993, 0.992, 0.997],
        [1.000, 0.990, 0.981, 0.998],
        [1.000, 0.993, 0.986, 0.999],
    ],
];

#[derive(Default)]
pub(super) struct RatesTable {
    counts: [[[[[f64; 2]; 4]; 6]; 6]; 2],
}
fn length_bucket(len: usize) -> usize {
    (len.ilog2() as usize).saturating_sub(1).min(5)
}
fn depth_bucket(depth: usize) -> usize {
    (usize::BITS - depth.leading_zeros()).min(5) as usize
}
impl RatesTable {
    pub fn clear_greedy(&mut self) {
        self.counts[0] = Default::default();
    }

    pub fn rates(&self, samples: bool, len: usize, depth: usize) -> [f32; 4] {
        let (l, d) = (length_bucket(len), depth_bucket(depth));
        std::array::from_fn(|a| {
            let [hits, count] = self.counts[samples as usize][l][d][a];
            ((hits + 4. * f64::from(PRIOR[l][d][a])) / (count + 4.)) as f32
        })
    }
    pub fn observe(&mut self, sampled: bool, len: usize, labels: &[(usize, bool)]) {
        if labels.is_empty() {
            return;
        }
        let counts = &mut self.counts[sampled as usize];
        let decay = (-(labels.len() as f64) / 4096.).exp2();
        for n in counts.iter_mut().flatten().flatten().flatten() {
            *n *= decay;
        }
        let l = length_bucket(len);
        for (depth, &(a, accepted)) in labels.iter().enumerate() {
            let cells = &mut counts[l][depth_bucket(depth)];
            for i in if a == 3 { [3, 4] } else { [a, 3] } {
                if i == 4 {
                    continue;
                }
                cells[i][0] += f64::from(accepted);
                cells[i][1] += 1.;
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lookup_preserves_overlaps_and_recent_ties() {
        let mut l = Lookup::default();
        let t = [1, 2, 3, 4, 5, 2, 3, 4, 6, 1, 2, 3, 4];
        l.append(&t[..8]);
        assert_eq!(l.copy(&t[..8], 3), [5, 2, 3]);
        l.append(&t);
        assert_eq!(l.copy(&t, 2), [5, 2]);
        let mut repeated = Lookup::default();
        let x = [7; 300];
        repeated.append(&x);
        assert_eq!(repeated.length, 64);
        assert_eq!(repeated.copy(&x, 15), [7]);
    }
}
