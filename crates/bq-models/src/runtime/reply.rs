//! Keep the latest complete reply page so the next conversation turn can
//! resume inside the answer. Only the retained portion of the branch can
//! become a prefix. A speculative path can fall short of a boundary.
use crate::{
    gpu::Gpu,
    state::{Snapshot, State, PAGE},
};

#[derive(Default)]
pub(super) struct Reply {
    latest: Option<(usize, Snapshot)>,
    scratch: Option<Snapshot>,
    rows: usize,
}

impl Reply {
    pub fn prepare(&mut self, gpu: &Gpu, state: &State, pos: usize, reach: usize) {
        let rows = PAGE - pos % PAGE;
        self.rows = 0;
        if rows > reach {
            return;
        }
        // Optional captures never evict a prompt or block live decoding.
        let g = state.geom;
        if self.scratch.is_none() {
            if gpu.memory.budget.saturating_sub(gpu.memory.used.get())
                < g.cached() + g.draft_window + 2 * g.base_bytes() + g.window + 65536
            {
                return;
            }
            let Ok(cell) = gpu.alloc(g.cached()) else {
                return;
            };
            let Ok(window) = gpu.alloc(g.draft_window) else {
                return;
            };
            self.scratch = Some(Snapshot {
                pages: vec![],
                cell,
                window,
            });
        }
        let mark = self.scratch.as_ref().unwrap();
        state.save_history(&mark.window, pos, pos + rows);
        self.rows = rows;
    }
    pub fn planned(&self) -> Option<(usize, &Snapshot)> {
        if self.rows == 0 {
            return None;
        }
        Some((self.rows, self.scratch.as_ref()?))
    }
    pub fn commit(&mut self, state: &State, pos: usize, kept: usize) {
        let rows = std::mem::take(&mut self.rows);
        if rows == 0 || rows > kept {
            return;
        }
        let at = pos + rows;
        let mut mark = self.scratch.take().unwrap();
        mark.pages = state.sealed_pages(at);
        if let Some((_, mut old)) = self.latest.replace((at, mark)) {
            old.pages.clear();
            self.scratch = Some(old);
        }
    }
    pub fn take(&mut self) -> Option<(usize, Snapshot)> {
        self.latest.take()
    }
}
