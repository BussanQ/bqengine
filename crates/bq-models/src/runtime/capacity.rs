//! Charge the whole prompt, but only a rolling headroom for output. Each
//! decode step also checks the actual page growth against both budgets.
use crate::state::{
    cold::{DENSE, RECENT},
    Geometry, ALIGN, CHUNK, MAX_LANES, PAGE, VERIFY,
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
    // Price the group before changing any lane. Keep short requests
    // resident and move the largest histories first when a pager is available.
    pub fn place(
        self,
        ram: Footprint,
        pager: Option<Footprint>,
        lanes: impl IntoIterator<Item = (usize, usize, u32, bool)>,
    ) -> Option<[bool; MAX_LANES]> {
        let mut spill = [false; MAX_LANES];
        let mut total = Room { memory: 0, disk: 0 };
        let mut options = vec![];
        for (i, (input, exact, max_tokens, spilled)) in lanes.into_iter().enumerate() {
            spill[i] = spilled;
            let cost = |s: Footprint| s.admission(input, exact, max_tokens);
            let bill = cost(if spilled { pager? } else { ram });
            total.memory += bill.memory;
            total.disk += bill.disk;
            if let Some(cold) = pager.filter(|_| !spilled) {
                let swap = cost(cold);
                if bill.memory > swap.memory {
                    options.push((bill.memory - swap.memory, swap.disk, i));
                }
            }
        }
        options.sort_unstable_by(|a, b| b.cmp(a));
        for (saved, disk, i) in options {
            if total.memory <= self.memory {
                break;
            }
            if total.disk + disk <= self.disk {
                total.memory -= saved;
                total.disk += disk;
                spill[i] = true;
            }
        }
        (total.memory <= self.memory && total.disk <= self.disk).then_some(spill)
    }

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
    /// A lane may grow beyond this reservation. Reprice it at its current
    /// position on every admission, including while waiting for a mask.
    pub fn admission(self, input: usize, pos: usize, max_tokens: u32) -> Room {
        const HEADROOM: usize = 4096;
        let end = input + max_tokens as usize;
        self.pages(end.min(pos.max(input) + HEADROOM))
    }

    /// Additional *committed* pages for the next verification. The fixed
    /// per-lane allowance covers speculative rows beyond the output limit.
    pub fn growth(self, pos: usize, remaining: usize) -> Room {
        let before = self.pages(pos);
        let after = self.pages(pos + remaining.min(VERIFY));
        Room {
            memory: after.memory - before.memory,
            disk: after.disk - before.disk,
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
    fn four_unbounded_answers_share_a_single_window() {
        let sizes = Footprint {
            page: 128,
            window: 0,
            history: 0,
            index: 0,
            disk: 0,
        };
        let mut room = sizes.pages(4 * (4096 + 512));
        for _ in 0..4 {
            assert!(room.reserve(sizes.admission(512, 0, 1_048_576 - 512)));
        }
        assert_eq!(room.memory, 0);
        assert_eq!(
            sizes.admission(512, 2048, 4096).memory,
            sizes.pages(4608).memory
        );
        assert_eq!(sizes.admission(512, 0, 16).memory, sizes.pages(528).memory);
        assert!(room.reserve(sizes.growth(2561, 16)));
        assert!(!room.reserve(sizes.growth(2560, 16)));
    }

    #[test]
    fn growing_answers_change_placement_only_when_needed() {
        let ram = Footprint {
            page: 128,
            window: 0,
            history: 0,
            index: 0,
            disk: 0,
        };
        let cold = Footprint {
            index: 16,
            disk: 112,
            ..ram
        };
        let mut room = ram.pages(16_384);
        room.disk = u64::MAX;
        let short = (128, 128, 64, false);
        let start = (512, 512, 50_000, false);
        let long = (512, 14_000, 50_000, false);
        assert_eq!(
            &room.place(ram, Some(cold), [short, start]).unwrap()[..2],
            &[false, false]
        );
        assert_eq!(
            &room.place(ram, Some(cold), [short, long]).unwrap()[..2],
            &[false, true]
        );
        assert!(room.place(ram, None, [short, long]).is_none());
        room.disk = 0;
        assert!(room.place(ram, Some(cold), [short, long]).is_none());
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
        assert_eq!(sizes.growth(8192, 1).disk, 112);
        assert_eq!(sizes.growth(8192, 1).memory, 16);
        assert_eq!(
            sizes.admission(256, 0, 1_000_000).disk,
            sizes.pages(4352).disk
        );
        assert_eq!(b.memory - a.memory, 16);
        a.memory = b.memory;
        assert!(!a.reserve(b));
        assert!(a.reserve(sizes.pages(8192)));
    }
}
