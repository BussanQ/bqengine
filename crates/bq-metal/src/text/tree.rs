//! Each proposed node has a private physical row. A packed path maps its
//! logical positions back to ancestor rows; a single chain needs no lookup.
use super::state::KV;
use super::{Prediction, State};

#[derive(Default)]
pub(super) struct Paths(pub [u32; 9]);
impl Paths {
    pub fn new(parents: &[usize]) -> Self {
        assert!(parents.len() <= 8 && parents.first() == Some(&0));
        let mut paths = Self::default();
        for (row, &parent) in parents.iter().enumerate().skip(1) {
            assert!(parent < row);
            let prev = paths.0[parent + 1];
            let depth = (prev >> 24) + 1;
            paths.0[row + 1] = (depth << 24) | (prev & 0x00ff_ffff) | ((row as u32) << (3 * depth));
            if parent + 1 != row {
                paths.0[0] = 1;
            }
        }
        paths
    }
    pub fn depth(&self, row: usize) -> usize {
        if self.0[0] == 0 {
            row
        } else {
            (self.0[row + 1] >> 24) as usize
        }
    }
    pub fn parent(&self, row: usize) -> usize {
        assert!(row > 0);
        if self.0[0] == 0 {
            return row - 1;
        }
        ((self.0[row + 1] >> (3 * (self.depth(row) - 1))) & 7) as usize
    }
}

pub(super) struct Tree {
    pub ids: Vec<u32>,
    pub parents: Vec<usize>,
}
impl Tree {
    pub fn chain(anchor: u32, rest: &[u32]) -> Self {
        let mut ids = vec![anchor];
        ids.extend_from_slice(rest);
        let mut parents = vec![0];
        parents.extend(0..rest.len());
        Self { ids, parents }
    }
    /// Select children only by the target's confirmed token. An EOS prediction
    /// is returned but must not consume a row in any of the state rings.
    pub fn confirmed(&self, truth: &[Prediction], stop: impl Fn(u32) -> bool) -> Vec<usize> {
        let mut path = vec![0];
        let mut row = 0;
        while !stop(truth[row].id) {
            let Some(child) = (row + 1..self.ids.len())
                .find(|&k| self.parents[k] == row && self.ids[k] == truth[row].id)
            else {
                break;
            };
            path.push(child);
            row = child;
        }
        path
    }
}

impl State {
    /// Physical indices on a path strictly increase, so copying live rows in
    /// this order cannot overwrite a later source. Only the final DeltaNet
    /// state is live, even when multiple branches were accepted.
    pub fn commit(&mut self, pos: usize, path: &[usize]) {
        let end = path[path.len() - 1] + 1;
        if end == path.len() {
            return;
        }
        let slide = super::gpu::slide;
        // The last committed row already has the right recurrent matrix in
        // every layer. Rotate the ring cursor instead of moving 60 MiB.
        self.delta_offset = (self.delta_offset + end - path.len()) % self.slots;
        for (depth, &row) in path.iter().enumerate() {
            if depth == row {
                continue;
            }
            let from = pos + row;
            let to = pos + depth;
            for buf in self.conv.iter().chain([&self.ple]) {
                slide(
                    buf,
                    from % super::CONV_RING,
                    to % super::CONV_RING,
                    8192 * 4,
                );
            }
            for buf in &self.kv {
                slide(buf, from, to, KV * self.kv_bytes);
            }
            for buf in &self.draft {
                slide(
                    buf,
                    from % super::DRAFT_RING,
                    to % super::DRAFT_RING,
                    512 * self.kv_bytes,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_sibling_can_win_and_continue() {
        let tree = Tree {
            ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
            parents: vec![0, 0, 1, 0, 3, 2, 4, 3],
        };
        let paths = Paths::new(&tree.parents);
        assert_eq!(
            (0..8).map(|i| paths.depth(i)).collect::<Vec<_>>(),
            [0, 1, 2, 1, 2, 3, 3, 2]
        );
        for (i, &parent) in tree.parents.iter().enumerate().skip(1) {
            assert_eq!(paths.parent(i), parent);
        }
        let truth = [4, 3, 6, 5, 7, 8, 9, 10].map(|id| Prediction { id, logit: 0. });
        assert_eq!(tree.confirmed(&truth, |_| false), [0, 3, 4, 6]);
        assert_eq!(tree.confirmed(&truth, |id| id == 5), [0, 3]);
        assert_eq!(Paths::default().parent(31), 30);
    }
}
