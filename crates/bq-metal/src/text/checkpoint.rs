//! Snapshots contain a single committed cursor, never a speculative tail or a
//! previously generated completion. Only the rows needed by the next step are saved.
use anyhow::{ensure, Context, Result};
use bq_cache::{CacheConfig, CacheHit, CacheSource, PageSet, PrefixCache};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::{Duration, Instant};

// Complete pages are immutable across append-only prefill. Store one page
// across all ten layers so a new checkpoint can reuse a single file prefix.
const PAGE: usize = 1024;
use super::gpu::Region;
use super::state::{DELTA, KV};
use super::{Prediction, Session, State, VOCAB};
use crate::Buffer;
use objc2_metal::MTLBuffer;

#[derive(Debug, Default)]
pub struct CacheReport {
    pub source: CacheSource,
    pub reused: usize,
    pub stored: usize,
    pub invalid: usize,
    pub shared_kv_bytes: usize,
    pub ssd_prefix_bytes: usize,
    /// Includes disk reads and integrity checks for a persistent hit.
    pub lookup: Duration,
    /// KV allocation and import of validated state into shared buffers.
    pub restore: Duration,
    /// Sum across any intermediate and final snapshots for this request.
    pub store: Duration,
}

pub(super) fn tail<'a>(
    regions: &mut Vec<Region<'a>>,
    buffer: &'a Buffer,
    pos: usize,
    depth: usize,
    ring: usize,
    stride: usize,
) {
    let count = depth.min(pos);
    let start = (pos - count) % ring;
    let first = count.min(ring - start);
    regions.push(Region {
        buffer,
        offset: start * stride,
        len: first * stride,
    });
    if first < count {
        regions.push(Region {
            buffer,
            offset: 0,
            len: (count - first) * stride,
        });
    }
}
impl State {
    fn regions(&self, pos: usize, kv_from: usize) -> Vec<Region<'_>> {
        let mut regions = Vec::with_capacity(96);
        for buffer in &self.delta {
            regions.push(Region {
                buffer,
                offset: (pos + self.delta_offset) % self.slots * DELTA * 4,
                len: DELTA * 4,
            });
        }
        for buffer in &self.conv {
            tail(&mut regions, buffer, pos, 3, super::CONV_RING, 8192 * 4);
        }
        tail(&mut regions, &self.ple, pos, 9, super::CONV_RING, 8192 * 4);
        for buffer in &self.draft {
            tail(
                &mut regions,
                buffer,
                pos,
                super::DRAFT_WINDOW,
                super::DRAFT_RING,
                512 * self.kv_bytes,
            );
        }
        if kv_from < pos {
            regions.extend(self.kv_regions(kv_from, pos - kv_from));
        }
        regions
    }
    fn kv_regions(&self, start: usize, n: usize) -> impl Iterator<Item = Region<'_>> {
        let stride = KV * self.kv_bytes;
        self.kv.iter().map(move |buffer| Region {
            buffer,
            offset: start * stride,
            len: n * stride,
        })
    }
    fn page_bytes(&self) -> usize {
        PAGE * KV * self.kv_bytes * self.kv.len()
    }
    fn snapshot_bytes(&self, pos: usize) -> usize {
        8 + self.regions(pos, 0).iter().map(|r| r.len).sum::<usize>()
    }
    fn page(&self, index: usize) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        data.try_reserve_exact(self.page_bytes())
            .context("allocating prefix page")?;
        for region in self.kv_regions(index * PAGE, PAGE) {
            region.append(&mut data);
        }
        Ok(data)
    }
    fn snapshot(&self, pos: usize, next: Prediction) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        let bytes = self.snapshot_bytes(pos) - (pos / PAGE) * self.page_bytes();
        data.try_reserve_exact(bytes)
            .context("allocating prefix snapshot")?;
        data.extend_from_slice(&next.id.to_le_bytes());
        data.extend_from_slice(&next.logit.to_le_bytes());
        for region in self.regions(pos, pos / PAGE * PAGE) {
            region.append(&mut data);
        }
        Ok(data)
    }
    fn import_pages(&mut self, pages: &PageSet) -> Result<()> {
        let stride = PAGE * KV * self.kv_bytes;
        let count = pages.slices().len();
        if count == 0 {
            return Ok(());
        }
        ensure!(
            pages.slices().all(|p| p.len() == self.page_bytes()),
            "invalid KV page size"
        );
        // One writer per layer. Only CPU slices cross the thread boundary,
        // and every page has already passed the snapshot checksum.
        std::thread::scope(|scope| -> Result<()> {
            for (layer, buffer) in self.kv.iter_mut().enumerate() {
                let bytes = stride * count;
                ensure!(bytes <= buffer.length(), "KV pages exceed layer capacity");
                // SAFETY: each KV layer is a separate, exclusively held shared
                // allocation. No GPU work is queued during checkpoint import.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        buffer
                            .contents()
                            .as_ptr()
                            .cast::<std::mem::MaybeUninit<u8>>(),
                        bytes,
                    )
                };
                std::thread::Builder::new().spawn_scoped(scope, move || {
                    let start = layer * stride;
                    for (row, page) in dst.chunks_exact_mut(stride).zip(pages.slices()) {
                        row.write_copy_of_slice(&page[start..start + stride]);
                    }
                })?;
            }
            Ok(())
        })
    }
    fn restore(&mut self, hit: &CacheHit, resident: bool) -> Result<Prediction> {
        let pos = hit.tokens;
        let data = &hit.data;
        ensure!(
            hit.pages.slices().len() == pos / PAGE
                && data.len() + pos / PAGE * self.page_bytes() == self.snapshot_bytes(pos),
            "invalid state size"
        );
        let id = u32::from_le_bytes(data[..4].try_into()?);
        let logit = f32::from_le_bytes(data[4..8].try_into()?);
        ensure!(
            id < VOCAB as u32 && logit.is_finite(),
            "invalid cached prediction"
        );
        if !resident {
            self.import_pages(&hit.pages)?;
        }
        let mut offset = 8;
        for region in self.regions(pos, if resident { pos } else { pos / PAGE * PAGE }) {
            region.import(&data[offset..offset + region.len]);
            offset += region.len;
        }
        Ok(Prediction { id, logit })
    }
}
// The snapshot includes the next prediction. Treat changes to the sampler
// separately so previously written greedy FP32 snapshots remain reusable.
fn checkpoint_key(
    weights: (u64, Option<u64>),
    capacity: usize,
    kv_bytes: usize,
    activations: super::Activations,
    sampling: super::sampling::Sampling,
) -> u64 {
    let mut key = DefaultHasher::new();
    (
        "qwen4-hc-v11",
        weights,
        capacity,
        kv_bytes,
        sampling.temperature.to_bits(),
        sampling.seed,
    )
        .hash(&mut key);
    if activations != super::Activations::Fp32 {
        ("projection-input-v2", activations).hash(&mut key);
    }
    if sampling.temperature.is_normal() {
        "metal-cdf-v1".hash(&mut key);
    }
    key.finish()
}

impl Session<'_> {
    pub fn configure_cache(&mut self, config: CacheConfig, spacing: usize) -> Result<()> {
        ensure!(
            spacing == 0 || (32..=self.capacity).contains(&spacing),
            "cache-step must be 0 or in 32..=max-context"
        );
        let key = checkpoint_key(
            self.weights,
            self.capacity,
            self.state.kv_bytes,
            self.gpu.activations,
            self.sampling,
        );
        self.cache = Some(PrefixCache::paged(
            key,
            config,
            PAGE,
            self.state.page_bytes(),
        )?);
        self.cache_step = spacing;
        Ok(())
    }
    /// Start an independent request, reusing the longest *exact* prefix.
    /// Incremental calls to `prefill` or `advance` never write the SSD.
    pub fn begin(&mut self, prompt: &[u32]) -> Result<(Prediction, CacheReport)> {
        ensure!(
            !prompt.is_empty()
                && prompt.len() <= self.capacity
                && prompt.iter().all(|&id| id < VOCAB as u32),
            "invalid prompt"
        );
        let Some(cache) = &mut self.cache else {
            self.reset();
            return Ok((self.prefill(prompt)?, CacheReport::default()));
        };
        let start_lookup = Instant::now();
        let hit = cache.lookup(prompt, |n| self.state.snapshot_bytes(n))?;
        let lookup = start_lookup.elapsed();
        let resident =
            hit.tokens <= self.resident_prompt && self.tokens.starts_with(&prompt[..hit.tokens]);
        self.reset();
        let mut report = CacheReport {
            lookup,
            source: hit.source,
            reused: hit.tokens,
            invalid: hit.invalid,
            ..Default::default()
        };
        if hit.tokens > 0 {
            let start_restore = Instant::now();
            // A resident prefix skips the page import. Preserve it if the
            // appended prompt itself forces the KV allocation to grow.
            let live = if resident { hit.tokens } else { 0 };
            self.state.reserve(&self.gpu, prompt.len(), live)?;
            let next = self.state.restore(&hit, resident)?;
            report.restore = start_restore.elapsed();
            self.tokens.extend_from_slice(&prompt[..hit.tokens]);
            if hit.tokens == prompt.len() {
                self.resident_prompt = prompt.len();
                return Ok((next, report));
            }
        }
        let mut pages = hit.pages;
        drop(hit.data);
        loop {
            let start = self.tokens.len();
            let end = start
                .checked_div(self.cache_step)
                .map_or(prompt.len(), |block| {
                    ((block + 1) * self.cache_step).min(prompt.len())
                });
            let next = self.prefill(&prompt[start..end])?;
            let start_store = Instant::now();
            if let Some(saved) = self
                .cache
                .as_mut()
                .context("missing prefix cache")?
                .save_paged(
                    &prompt[..end],
                    self.state.snapshot_bytes(end),
                    &mut pages,
                    || self.state.snapshot(end, next),
                    |i| self.state.page(i),
                )?
            {
                report.stored += 1;
                report.shared_kv_bytes += saved.shared_bytes;
                report.ssd_prefix_bytes += saved.copied_prefix_bytes;
            }
            report.store += start_store.elapsed();
            if end == prompt.len() {
                self.resident_prompt = end;
                return Ok((next, report));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::{
        gpu::{get, put, Gpu},
        KvFormat,
    };
    #[test]
    fn checkpoint_identity_separates_activation_kv_sampling_and_weights() {
        use super::super::{sampling::Sampling, Activations};
        let weights = (42u64, Some(5u64));
        let greedy = Sampling {
            temperature: 0.,
            seed: 71,
        };
        let sampled = Sampling {
            temperature: 0.65,
            seed: 71,
        };
        let key = |w, kv, act, s| checkpoint_key(w, 8192, kv, act, s);
        let fp = Activations::Fp32;
        let bf = Activations::Bf16;
        let entries = [
            key(weights, 2, fp, greedy),
            key(weights, 2, bf, greedy),
            key(weights, 4, bf, greedy),
            key(weights, 2, bf, sampled),
            key(
                weights,
                2,
                bf,
                Sampling {
                    seed: 72,
                    ..sampled
                },
            ),
            key((42, None), 2, bf, sampled),
            key((43, Some(5)), 2, bf, sampled),
        ];
        assert_eq!(
            entries
                .into_iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            entries.len()
        );
        let mut old = DefaultHasher::new();
        (
            "qwen4-hc-v11",
            weights,
            8192usize,
            2usize,
            0f32.to_bits(),
            71u64,
        )
            .hash(&mut old);
        assert_eq!(entries[0], old.finish());
        let mut old_sampled = DefaultHasher::new();
        (
            "qwen4-hc-v11",
            weights,
            8192usize,
            2usize,
            0.65f32.to_bits(),
            71u64,
        )
            .hash(&mut old_sampled);
        assert_ne!(key(weights, 2, fp, sampled), old_sampled.finish());
    }

    #[test]
    fn ring_checkpoint_restores_only_live_rows() -> Result<()> {
        let gpu = Gpu::new(KvFormat::Bf16)?;
        let buffer = gpu.floats(64)?;
        let values: Vec<f32> = (0..64).map(|n| n as f32 + 1.).collect();
        put(&buffer, 0, &values);
        let mut parts = vec![];
        tail(&mut parts, &buffer, 66, 9, 64, 4);
        let mut bytes = vec![];
        for r in &parts {
            let mut b = vec![];
            r.append(&mut b);
            bytes.push(b);
        }
        put(&buffer, 0, &[0.; 64]);
        for (r, b) in parts.iter().zip(&bytes) {
            r.import(b);
        }
        let mut restored = [0.; 64];
        get(&buffer, 0, &mut restored);
        assert_eq!(&restored[57..], &values[57..]);
        assert_eq!(&restored[..2], &values[..2]);
        assert_eq!(&restored[2..57], &[0.; 55]);
        Ok(())
    }
}

#[cfg(test)]
mod import_tests {
    use super::*;
    use crate::text::{gpu::Gpu, KvFormat};

    #[test]
    fn sealed_pages_scatter_to_independent_kv_layers() -> Result<()> {
        let gpu = Gpu::new(KvFormat::Bf16)?;
        let mut state = State::new(&gpu, PAGE * 2, false, KvFormat::Bf16)?;
        // Preserve the actual layer stride but keep this fixture small.
        state.kv.truncate(2);
        let stride = PAGE * KV * state.kv_bytes;
        let size = state.page_bytes();
        let tokens = vec![1; PAGE * 2];
        let config = CacheConfig {
            memory_bytes: 3 * size,
            ..Default::default()
        };
        let mut cache = PrefixCache::paged(1, config, PAGE, size)?;
        let mut pages = PageSet::default();
        let fixture = |i: usize| {
            let mut bytes = vec![0; size];
            for (layer, row) in bytes.chunks_mut(stride).enumerate() {
                row.fill((i * 2 + layer + 1) as u8);
            }
            Ok(bytes)
        };
        cache.save_paged(&tokens, 2 * size + 1, &mut pages, || Ok(vec![1]), fixture)?;
        state.import_pages(&pages)?;
        for (i, expected) in pages.slices().enumerate() {
            assert_eq!(state.page(i)?, expected);
        }
        state.kv.pop();
        assert!(state.import_pages(&pages).is_err());
        Ok(())
    }
}
