//! One snapshot per exact prompt. Keep all global K/V but only the visible
//! local and draft windows. Each logical visit has a separate convolution tail.
use super::super::{checkpoint::tail, gpu::Region};
use super::state::{CONV_RING, CONV_WIDTH};
use super::{CacheReport, Inkling, Prediction, State, Verification, DRAFT_RING, VOCAB};
use anyhow::{ensure, Context, Result};
use bq_cache::{CacheConfig, PrefixCache};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::Instant;

impl State {
    fn image(&self, pos: usize, with_kv: bool) -> Vec<Region<'_>> {
        let mut result = Vec::with_capacity(160);
        // Short convolution tails change even in a brief completion. Keep
        // them before the windows so a resident hit can stop after the tails.
        for v in &self.visits {
            tail(&mut result, &v.conv, pos, 3, CONV_RING, 4 * CONV_WIDTH);
        }
        if !with_kv {
            return result;
        }
        for (i, v) in self.visits.iter().enumerate() {
            let keep = if i % 6 == 5 { pos } else { 1024 };
            tail(&mut result, &v.kv, pos, keep, v.capacity, self.stride);
        }
        for kv in &self.draft {
            tail(&mut result, kv, pos, 2048, DRAFT_RING, self.stride);
        }
        result
    }
    fn image_len(&self, pos: usize) -> usize {
        8 + (8 * pos + 40 * pos.min(1024) + self.draft.len() * pos.min(2048)) * self.stride
            + 48 * pos.min(3) * CONV_WIDTH * 4
    }
    fn snapshot(&self, pos: usize, next: Prediction) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        let size = self.image_len(pos);
        data.try_reserve_exact(size)
            .context("allocating Inkling snapshot")?;
        data.extend_from_slice(&next.id.to_le_bytes());
        data.extend_from_slice(&next.logit.to_le_bytes());
        for region in self.image(pos, true) {
            region.append(&mut data);
        }
        ensure!(data.len() == size, "inconsistent Inkling snapshot length");
        Ok(data)
    }
    fn restore(&mut self, pos: usize, data: &[u8], resident: bool) -> Result<Prediction> {
        ensure!(
            data.len() == self.image_len(pos),
            "incompatible Inkling snapshot length"
        );
        let id = u32::from_le_bytes(data[..4].try_into()?);
        let logit = f32::from_le_bytes(data[4..8].try_into()?);
        ensure!(
            (id as usize) < VOCAB && logit.is_finite(),
            "invalid cached Inkling prediction"
        );
        let mut offset = 8;
        for region in self.image(pos, !resident) {
            let end = offset + region.len;
            region.import(&data[offset..end]);
            offset = end;
        }
        Ok(Prediction { id, logit })
    }
}

// The next write at start + capacity wraps to the first live row.
// Include all speculative writes, including the rows rejected by the target.
fn windows_live(pos: usize, high_water: usize, local_capacity: usize) -> bool {
    pos <= high_water
        && high_water <= pos.saturating_sub(1024) + local_capacity
        && high_water <= pos.saturating_sub(2048) + DRAFT_RING
}

impl Inkling<'_> {
    pub fn configure_cache(&mut self, config: CacheConfig, spacing: usize) -> Result<()> {
        ensure!(
            spacing == 0 || (32..=self.capacity).contains(&spacing),
            "invalid Inkling checkpoint spacing"
        );
        let mut hash = DefaultHasher::new();
        (
            if self.gpu.inkling_tiles() {
                "inkling2-iq1-tiles-v3"
            } else {
                "inkling2-iq1-v3"
            },
            self.weights,
            self.capacity,
            self.gpu.activations,
            self.state.stride,
            self.sampling.temperature.to_bits(),
            self.sampling.seed,
        )
            .hash(&mut hash);
        self.cache = Some(PrefixCache::new(hash.finish(), config)?);
        self.cache_step = spacing;
        Ok(())
    }
    pub fn begin(&mut self, prompt: &[u32]) -> Result<(Prediction, CacheReport)> {
        ensure!(
            !prompt.is_empty()
                && prompt.len() <= self.capacity
                && prompt.iter().all(|&id| (id as usize) < VOCAB),
            "invalid Inkling prompt"
        );
        self.pos = 0;
        self.stats = Verification::default();
        self.history.clear();
        if self.gpu.inkling_tiles() && self.draft.is_some() {
            self.history.extend_from_slice(prompt);
        }
        let Some(cache) = &mut self.cache else {
            return Ok((self.prefill(prompt)?, CacheReport::default()));
        };
        let lookup = Instant::now();
        let hit = cache.lookup(prompt, |n| self.state.image_len(n))?;
        let mut report = CacheReport {
            lookup: lookup.elapsed(),
            source: hit.source,
            reused: hit.tokens,
            invalid: hit.invalid,
            ..Default::default()
        };
        let resident = self.last_prompt.starts_with(&prompt[..hit.tokens])
            && windows_live(hit.tokens, self.high_water, self.state.visits[0].capacity);
        self.last_prompt.clear();
        self.high_water = prompt.len();
        if hit.tokens > 0 {
            let restore = Instant::now();
            let next = self.state.restore(hit.tokens, &hit.data, resident)?;
            self.pos = hit.tokens;
            report.restore = restore.elapsed();
            if self.pos == prompt.len() {
                self.last_prompt.extend_from_slice(prompt);
                return Ok((next, report));
            }
        }
        drop(hit);
        loop {
            let end = self
                .pos
                .checked_div(self.cache_step)
                .map_or(prompt.len(), |k| {
                    ((k + 1) * self.cache_step).min(prompt.len())
                });
            let next = self.prefill(&prompt[self.pos..end])?;
            let store = Instant::now();
            let cache = self.cache.as_mut().context("missing Inkling cache")?;
            if cache.save(&prompt[..end], self.state.image_len(end), || {
                self.state.snapshot(end, next)
            })? {
                report.stored += 1;
            }
            report.store += store.elapsed();
            if end == prompt.len() {
                self.last_prompt.extend_from_slice(prompt);
                return Ok((next, report));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resident_hit_stops_at_the_first_overwritten_row() {
        assert!(windows_live(530, 1536, 1536));
        assert!(!windows_live(530, 1537, 1536));
        assert!(windows_live(2317, 2829, 1536));
        assert!(!windows_live(2317, 2830, 1536));
        assert!(!windows_live(2200, 2100, 1536));
        assert!(windows_live(2540, 4588, 8192));
        assert!(!windows_live(2540, 4589, 8192));
    }
}
