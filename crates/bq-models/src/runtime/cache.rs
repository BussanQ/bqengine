//! Page-aligned prefix marks. Only complete pages are shared, and only
//! under the same cache salt and media digests.
use super::{
    disk::Disk,
    request::{Lane, Request},
};
use crate::{
    gpu::Gpu,
    state::{cold::RECENT, Page, Snapshot, State, CHUNK, PAGE, WINDOW},
};
use anyhow::Result;
use sha2::{Digest, Sha256};
use std::collections::{HashSet, VecDeque};

struct Entry {
    key: [u8; 32],
    len: usize,
    state: Snapshot,
    following: Option<([u8; 32], Page)>,
}
#[derive(Default)]
pub(super) struct Cache {
    entries: VecDeque<Entry>,
    pub disk: Option<Disk>,
}

fn digest(r: &Request, end: usize) -> [u8; 32] {
    let mut h = Sha256::new();
    let j = &r.job;
    h.update(j.salt_lo.to_le_bytes());
    h.update(j.salt_hi.to_le_bytes());
    h.update((end as u32).to_le_bytes());
    h.update(bytemuck::cast_slice::<_, u8>(&j.prompt[..end]));
    for im in &j.images {
        if im.offset as usize >= end {
            break;
        }
        h.update(im.lo.to_le_bytes());
        h.update(im.hi.to_le_bytes());
        for n in [
            im.offset,
            im.tokens,
            im.h,
            im.w,
            im.content_h,
            im.content_w,
            im.frames,
            im.pool,
        ] {
            h.update(n.to_le_bytes());
        }
    }
    h.finalize().into()
}

fn mark(r: &Request) -> usize {
    r.input.saturating_sub((r.job.tail as usize).max(1)) / PAGE * PAGE
}

/// Only a complete page before either generation prompt can be shared.
/// Visual spans have ordinary placeholder IDs, so check their identities
/// and geometry independently of the text.
fn common(a: &Request, b: &Request) -> usize {
    let (left, right) = (&a.job, &b.job);
    if (left.salt_lo, left.salt_hi) != (right.salt_lo, right.salt_hi) {
        return 0;
    }
    let limit = mark(a).min(mark(b));
    let text = left.prompt[..limit]
        .iter()
        .zip(&right.prompt)
        .take_while(|(x, y)| x == y)
        .count();
    let mut at = text;
    let mut images = left.images.iter();
    let mut other = right.images.iter();
    loop {
        match (images.next(), other.next()) {
            (None, None) => break,
            (Some(x), Some(y)) if x == y => continue,
            (x, y) => {
                for image in x.into_iter().chain(y) {
                    at = at.min(image.offset as usize);
                }
                break;
            }
        }
    }
    at / PAGE * PAGE
}

/// A prompt's generation marker can change between turns. Capture the
/// last strict page before it and the shared system prefix. Long prompts
/// also checkpoint every 8K tokens, away from either endpoint.
pub(super) fn boundaries(r: &Request, restored: usize) -> VecDeque<usize> {
    let end = mark(r);
    let head = (r.job.head as usize) / PAGE * PAGE;
    let interval = 8192;
    let first = (restored + CHUNK).next_multiple_of(interval);
    let mut points = (first..=end.saturating_sub(CHUNK))
        .step_by(interval)
        .collect::<Vec<_>>();
    if restored < head && head < end {
        points.push(head);
    }
    if end > restored {
        points.push(end);
    }
    points.sort_unstable();
    points.dedup();
    points.into()
}
impl Cache {
    pub fn new(disk: Option<Disk>) -> Self {
        Self {
            disk,
            ..Self::default()
        }
    }
    pub fn pump(&mut self, wait: bool) -> Result<bool> {
        match &mut self.disk {
            Some(tier) => tier.pump(wait),
            None => Ok(true),
        }
    }
    /// Wait for a runnable peer that is computing this very prefix.
    /// A waiter owns no device state. Remember the boundary so further
    /// scheduling ticks do not rescan a long prompt.
    pub fn defer(&self, r: &mut Request, active: &mut [Lane]) -> bool {
        if let Some((owner, end)) = r.waiter {
            if active
                .iter()
                .any(|l| l.job().id == owner && l.pos < end && l.ready())
            {
                return true;
            }
            r.waiter = None;
        }
        for l in active {
            if !l.ready() || l.decoding() || l.job().priority > r.job.priority {
                continue;
            }
            let shared = common(&l.req, r);
            if shared <= l.pos {
                continue;
            }
            // Once earlier prompt chunks have skipped unneeded draft
            // rows, only a full new window can establish a new mark.
            let mut end = shared;
            if l.pos != 0 && !l.restore && shared - l.pos < WINDOW {
                let Some(&prior) = l.marks.iter().rev().find(|&&n| n <= shared) else {
                    continue;
                };
                end = prior;
            }
            if self
                .entries
                .iter()
                .rev()
                .any(|e| e.len >= end && e.len <= mark(r) && e.key == digest(r, e.len))
            {
                return false;
            }
            if let Err(at) = l.marks.binary_search(&end) {
                l.marks.insert(at, end);
            }
            r.waiter = Some((l.job().id, end));
            return true;
        }
        false
    }
    pub fn restore(&mut self, gpu: &Gpu, r: &Request, state: &mut State) -> Result<(usize, usize)> {
        let max = mark(r);
        let mut keys = std::collections::HashMap::new();
        let mut hit = None;
        let mut best = 0;
        for (i, e) in self.entries.iter().enumerate().rev() {
            if e.len <= best || e.len > max {
                continue;
            }
            if e.key == *keys.entry(e.len).or_insert_with(|| digest(r, e.len)) {
                hit = Some(i);
                best = e.len;
                if best == max {
                    break;
                }
            }
        }
        let memory = hit.and_then(|i| self.entries.remove(i));
        let stored = self.disk.as_ref().and_then(|tier| {
            tier.find(best, max, |n| {
                *keys.entry(n).or_insert_with(|| digest(r, n))
            })
        });
        if let Some((end, key)) = stored {
            let g = state.geom;
            let needed = g.cached()
                + g.draft_window
                + (end / PAGE) * (g.base_bytes() + 16384)
                + (end / PAGE).min(g.history().div_ceil(PAGE)) * g.window
                + 32768;
            if self.reserve(gpu, needed) {
                if let Some(snapshot) = self.disk.as_mut().unwrap().read(gpu, end, &key) {
                    if let Some(entry) = memory {
                        self.entries.push_back(entry);
                    }
                    state.restore(gpu, &snapshot)?;
                    self.entries.push_back(Entry {
                        key,
                        len: end,
                        state: snapshot,
                        following: None,
                    });
                    return Ok((end, end));
                }
            }
        }
        if let Some(entry) = memory {
            state.restore(gpu, &entry.state)?;
            self.entries.push_back(entry);
        }
        Ok((best, 0))
    }
    pub fn publish(&mut self, r: &Request, len: usize, state: Snapshot) {
        let key = digest(r, len);
        if self.entries.iter().any(|e| e.key == key) {
            return;
        }
        if let Some(t) = &mut self.disk {
            t.save(&key, len, &state);
        }
        self.entries.push_back(Entry {
            key,
            len,
            state,
            following: None,
        });
    }
    /// A full final prompt page can share the previously published KV
    /// even though the last rows were evaluated again to obtain logits.
    /// Sliding windows must keep every layer from the same evaluation.
    pub fn publish_tail(&mut self, r: &Request, state: &mut State) -> usize {
        let n = r.input;
        if state.geom.window != 0 || !n.is_multiple_of(PAGE) || n <= PAGE {
            return 0;
        }
        let prefix = digest(r, n - PAGE);
        let Some(entry) = self.entries.iter_mut().rev().find(|e| e.key == prefix) else {
            return 0;
        };
        let tail = digest(r, n);
        let page = &mut state.pages[n / PAGE - 1];
        if let Some((key, canonical)) = &entry.following {
            if *key == tail && canonical.cold.is_none() {
                *page = canonical.clone();
                state.refresh_page(n / PAGE - 1);
                return PAGE;
            }
        } else {
            entry.following = Some((tail, page.clone()));
        }
        0
    }

    /// Keep the dense prefix and the most recent window resident. A
    /// prefix snapshot can share a sealed backing record with its lane.
    pub fn evict_history(&mut self, gpu: &Gpu, state: &mut State, pos: usize) -> Result<()> {
        let end = (pos / PAGE).saturating_sub(RECENT);
        if end <= state.through {
            return Ok(());
        }
        let Some(tier) = self.disk.as_mut() else {
            return Ok(());
        };
        for i in state.through..end {
            let page = &mut state.pages[i];
            if page.cold.is_some() {
                continue;
            }
            let cold = tier.evict(gpu, page)?;
            let addr = page.base.address();
            for entry in &mut self.entries {
                let slot = if i == entry.state.pages.len() {
                    entry.following.as_mut().map(|(_, p)| p)
                } else {
                    entry.state.pages.get_mut(i)
                };
                if let Some(page) = slot.filter(|p| p.base.address() == addr) {
                    *page = cold.clone();
                }
            }
            *page = cold;
            state.refresh_page(i);
        }
        state.through = end;
        Ok(())
    }

    /// Count each shared page once. Scan newest first so memory pressure
    /// can reclaim old turns without dropping a newly completed prompt.
    fn recent(&self, limit: usize) -> (usize, usize) {
        let mut seen = HashSet::new();
        let mut bytes = 0;
        let mut keep = 0;
        for entry in self.entries.iter().rev() {
            let mut extra = 0;
            let mut include = |buf: &crate::gpu::Buf| {
                if seen.insert(buf.address()) {
                    extra += buf.len;
                }
            };
            include(&entry.state.cell);
            include(&entry.state.window);
            for page in entry
                .state
                .pages
                .iter()
                .chain(entry.following.as_ref().map(|(_, p)| p))
            {
                include(&page.base);
                if let Some(buf) = &page.window {
                    include(buf);
                }
            }
            if extra > limit - bytes {
                break;
            }
            bytes += extra;
            keep += 1;
        }
        (keep, bytes)
    }
    pub fn bytes(&self) -> usize {
        self.recent(usize::MAX).1
    }
    pub fn trim(&mut self, limit: usize) {
        if limit == 0 {
            self.entries.clear();
        } else {
            let (keep, _) = self.recent(limit);
            self.entries.drain(..self.entries.len() - keep);
        }
    }
    pub fn reserve(&mut self, gpu: &Gpu, bytes: usize) -> bool {
        while gpu.memory.budget.saturating_sub(gpu.memory.used.get()) < bytes {
            if self.entries.pop_front().is_none() {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{descriptor::Layout, Image, Job};
    use bq_core::Family;
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn warning_keeps_the_newest_shared_pages_within_budget() -> Result<()> {
        let gpu = Gpu::new(1 << 30)?;
        let mut cache = Cache::default();
        let base = gpu.alloc(4096)?;
        for key in 0..4u8 {
            cache.entries.push_back(Entry {
                key: [key; 32],
                len: PAGE,
                state: Snapshot {
                    pages: vec![Page {
                        base: base.clone(),
                        cold: None,
                        window: None,
                    }],
                    cell: gpu.alloc(512)?,
                    window: gpu.alloc(512)?,
                },
                following: None,
            });
        }
        assert_eq!(cache.bytes(), 8192);
        cache.trim(6144);
        assert_eq!(cache.bytes(), 6144);
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.entries[0].key, [2; 32]);
        cache.trim(0);
        assert!(cache.entries.is_empty());
        Ok(())
    }

    fn prompt() -> Request {
        Request::new(
            Job {
                prompt: (0..321).collect(),
                max_tokens: 8,
                top_p: 1.,
                repetition: 1.,
                ..Job::default()
            },
            Layout::for_family(Family::Qwen4),
            1024,
        )
        .unwrap()
    }
    #[test]
    fn default_history_spacing_and_last_prompt_mark() {
        let mut r = prompt();
        r.input = 20001;
        r.job.prompt.resize(r.input, 1);
        assert_eq!(boundaries(&r, 0), [8192, 16384, 20000]);
        assert_eq!(boundaries(&r, 8192), [16384, 20000]);
    }
    #[test]
    fn shared_prompt_stops_before_tail_salt_or_media_change() {
        let mut a = prompt();
        let mut b = prompt();
        assert_eq!(common(&a, &b), 320);
        b.job.tail = 40;
        assert_eq!(common(&a, &b), 256);
        b.job.prompt[159] = 44;
        assert_eq!(common(&a, &b), 128);
        let image = Image {
            offset: 68,
            tokens: 32,
            h: 8,
            w: 16,
            lo: 4,
            hi: 5,
            content_h: 8,
            content_w: 16,
            frames: 1,
            pool: 1,
        };
        b.job.images.push(image.clone());
        assert_eq!(common(&a, &b), 64);
        a.job.images.push(image);
        assert_eq!(common(&a, &b), 128);
        a.job.images[0].lo += 1;
        assert_eq!(common(&a, &b), 64);
        a.job.salt_hi = 2;
        assert_eq!(common(&a, &b), 0);
    }
}
