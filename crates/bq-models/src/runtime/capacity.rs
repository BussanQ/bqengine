//! Admission reserves room for each request up to its declared output
//! limit. Cached pages are evictable, active state and sparse indices are
//! not. A long job can wait for a lane to drain without failing its peers.
use crate::state::{
    cold::{DENSE, RECENT},
    Geometry, ALIGN, CHUNK, PAGE, VERIFY,
};

#[derive(Debug, Clone, Copy)]
pub(super) struct Footprint {
    page: usize,
    window: usize,
    history: usize,
    index: usize,
    disk: u64,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Room {
    pub memory: usize,
    pub disk: u64,
}

impl Room {
    pub fn reserve(&mut self, need: Self) -> bool {
        if self.memory < need.memory || self.disk < need.disk {
            return false;
        }
        self.memory -= need.memory;
        self.disk -= need.disk;
        true
    }
}

impl Footprint {
    pub fn new(g: Geometry, spill: bool) -> Self {
        Self {
            page: g.base_bytes().next_multiple_of(ALIGN),
            window: g.window.next_multiple_of(ALIGN),
            history: g.history(),
            index: if spill { g.index_bytes() } else { 0 },
            disk: if spill { g.spill_bytes() } else { 0 },
        }
    }
    // One extra page per lane accommodates a final speculative step
    // straddling the context limit. Each address table is its own buffer.
    pub fn fixed(self, g: Geometry, context: usize) -> usize {
        let table = ((context + VERIFY).div_ceil(PAGE) * 8).next_multiple_of(ALIGN);
        g.lane_bytes() + table * 3 + self.page + self.window
    }
    pub fn pages(self, context: usize) -> Room {
        let pages = context.div_ceil(PAGE);
        // The prompt may append a full command before its previous
        // sliding window is retired, even with a non-aligned start.
        let windows = pages.min((self.history + CHUNK + PAGE - 1).div_ceil(PAGE));
        let resident = if self.disk > 0 {
            pages.min(DENSE + RECENT + CHUNK / PAGE + 1)
        } else {
            pages
        };
        Room {
            memory: resident * self.page + (pages - resident) * self.index + windows * self.window,
            disk: (pages.saturating_sub(DENSE + RECENT) as u64) * self.disk,
        }
    }
    pub fn resident_pages(self, memory: usize) -> usize {
        let max_windows = (self.history + CHUNK + PAGE - 1).div_ceil(PAGE);
        let first = (memory / (self.page + self.window)).min(max_windows);
        if first < max_windows {
            return first;
        }
        first + (memory - first * (self.page + self.window)) / self.page
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn long_prompts_share_only_available_pages() {
        let sizes = Footprint {
            page: 64,
            window: 48,
            history: 1023,
            index: 0,
            disk: 0,
        };
        for pages in [1, 2, 31, 32, 33, 48, 64, 95, 96, 97, 98, 100, 128, 256, 512] {
            let job = sizes.pages(pages * PAGE);
            assert_eq!(sizes.resident_pages(job.memory), pages);
            assert_eq!(sizes.resident_pages(job.memory - 1), pages - 1);
            let mut free = job;
            assert!(free.reserve(job));
            assert!(!free.reserve(sizes.pages(PAGE)));
        }
    }
    #[test]
    fn sparse_prefix_still_needs_indices_and_disk() {
        let sizes = Footprint {
            page: 128,
            window: 0,
            history: 0,
            index: 16,
            disk: 112,
        };
        let mut a = sizes.pages(8192);
        let b = sizes.pages(8192 + PAGE);
        assert_eq!(b.disk - a.disk, 112);
        assert_eq!(b.memory - a.memory, 16);
        a.memory = b.memory;
        assert!(!a.reserve(b));
        assert!(a.reserve(sizes.pages(8192)));
    }
}
