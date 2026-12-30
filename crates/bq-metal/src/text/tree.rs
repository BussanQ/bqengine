//! Commit only the verifier's confirmed path to device state.
use super::{state::KV, State};
pub(super) use bq_dflash::{Paths, Tree};

impl State {
    /// Physical indices on a path strictly increase, so copying live rows in
    /// this order cannot overwrite a later source. Only the final DeltaNet
    /// state is live, even when multiple branches were accepted.
    pub fn commit(&mut self, pos: usize, path: &[usize]) {
        if let Some(tiled) = &mut self.tiled {
            tiled.pending = path.iter().skip(1).fold(0, |mask, &i| mask | (1 << i));
        }
        let end = path[path.len() - 1] + 1;
        if end == path.len() {
            return;
        }
        let slide = super::gpu::slide;
        // The last committed row already has the right recurrent matrix in
        // every layer. Rotate the ring cursor instead of moving 60 MiB.
        if self.tiled.is_none() {
            self.delta_offset = (self.delta_offset + end - path.len()) % self.slots;
        }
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
