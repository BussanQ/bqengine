//! Bounded PLE rows and exact, independently budgeted prefix checkpoints.
mod prefix;
use anyhow::{ensure, Result};
pub use prefix::{CacheConfig, CacheHit, CacheSource, PageSet, PrefixCache, Saved};
use std::collections::HashMap;

pub struct Rows {
    width: usize,
    data: Vec<f32>,
    keys: Vec<Option<usize>>,
    slots: HashMap<usize, usize>,
    next: usize,
    pub hits: usize,
    pub misses: usize,
}
impl Rows {
    pub fn new(width: usize, capacity: usize) -> Result<Self> {
        ensure!(
            width > 0
                && capacity > 0
                && width
                    .checked_mul(capacity)
                    .is_some_and(|n| n <= 64 * 1024 * 1024),
            "invalid row cache size"
        );
        Ok(Self {
            width,
            data: vec![0.; width * capacity],
            keys: vec![None; capacity],
            slots: HashMap::new(),
            next: 0,
            hits: 0,
            misses: 0,
        })
    }
    pub fn get(
        &mut self,
        key: usize,
        fill: impl FnOnce(&mut [f32]) -> Result<()>,
    ) -> Result<&[f32]> {
        let slot = if let Some(&slot) = self.slots.get(&key) {
            self.hits += 1;
            slot
        } else {
            self.misses += 1;
            let slot = self.next;
            if let Some(old) = self.keys[slot].take() {
                self.slots.remove(&old);
            }
            fill(&mut self.data[slot * self.width..(slot + 1) * self.width])?;
            self.keys[slot] = Some(key);
            self.slots.insert(key, slot);
            self.next = (slot + 1) % self.keys.len();
            slot
        };
        Ok(&self.data[slot * self.width..(slot + 1) * self.width])
    }

    /// Gather rows of an immutable, potentially file-backed table. Independent
    /// page faults can run concurrently. Replay in input order so FIFO eviction,
    /// duplicate hits and the contents of even a one-row cache are deterministic.
    pub fn gather(
        &mut self,
        keys: &[usize],
        output: &mut [f32],
        load: impl Fn(usize, &mut [f32]) -> Result<()> + Sync,
    ) -> Result<()> {
        let width = self.width;
        ensure!(
            keys.len().checked_mul(width) == Some(output.len()),
            "wrong gather size"
        );
        // Bound temporary storage even for an unusually wide row or a long prompt.
        let batch = (1_048_576 / width).clamp(1, 8192);
        for (keys, out) in keys.chunks(batch).zip(output.chunks_mut(batch * width)) {
            let mut indices = HashMap::new();
            let mut missing = Vec::new();
            if keys.len() >= 16 {
                for &key in keys {
                    if !self.slots.contains_key(&key) {
                        indices.entry(key).or_insert_with(|| {
                            missing.push(key);
                            missing.len() - 1
                        });
                    }
                }
            }
            let mut loaded = Vec::new();
            if missing.len() >= 16 {
                loaded.resize(missing.len() * width, 0.);
                let span = missing.len().div_ceil(16).max(4);
                std::thread::scope(|scope| -> Result<()> {
                    let mut workers = Vec::new();
                    let read = &load;
                    for (run, rows) in missing.chunks(span).zip(loaded.chunks_mut(span * width)) {
                        workers.push(std::thread::Builder::new().spawn_scoped(
                            scope,
                            move || {
                                run.iter()
                                    .zip(rows.chunks_exact_mut(width))
                                    .try_for_each(|(&key, row)| read(key, row))
                            },
                        )?);
                    }
                    for worker in workers {
                        worker.join().expect("PLE row reader panicked")?;
                    }
                    Ok(())
                })?;
            }
            for (&key, dst) in keys.iter().zip(out.chunks_exact_mut(width)) {
                let row = self.get(key, |row| {
                    // A key resident at the start can be evicted during replay.
                    if !loaded.is_empty() {
                        if let Some(&index) = indices.get(&key) {
                            row.copy_from_slice(&loaded[index * width..(index + 1) * width]);
                            return Ok(());
                        }
                    }
                    load(key, row)
                })?;
                dst.copy_from_slice(row);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parallel_gather_preserves_fifo_hits_and_deduplicates_reads() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let reads = AtomicUsize::new(0);
        let keys = (0..37).chain(0..37).chain([36, 36, 1]).collect::<Vec<_>>();
        for capacity in [1, 3, 100] {
            let mut batch = Rows::new(2, capacity)?;
            let mut serial = Rows::new(2, capacity)?;
            let mut out = vec![0.; keys.len() * 2];
            let fill = |id: usize, row: &mut [f32]| {
                row.copy_from_slice(&[id as f32, -(id as f32)]);
                Ok(())
            };
            for pass in 0..2 {
                reads.store(0, Ordering::Relaxed);
                batch.gather(&keys, &mut out, |id, row| {
                    reads.fetch_add(1, Ordering::Relaxed);
                    fill(id, row)
                })?;
                if pass == 0 {
                    assert_eq!(reads.load(Ordering::Relaxed), 37);
                }
                for (&id, row) in keys.iter().zip(out.as_chunks::<2>().0) {
                    assert_eq!(row, serial.get(id, |dst| fill(id, dst))?);
                }
                assert_eq!(batch.keys, serial.keys);
                assert_eq!((batch.hits, batch.misses), (serial.hits, serial.misses));
            }
        }
        Ok(())
    }

    #[test]
    fn parallel_gather_rejects_bad_sizes_and_does_not_publish_failed_reads() -> Result<()> {
        let mut rows = Rows::new(2, 32)?;
        let keys = (0..31).collect::<Vec<_>>();
        assert!(rows.gather(&keys, &mut [0.; 61], |_, _| panic!()).is_err());
        let mut out = [0.; 62];
        assert!(rows
            .gather(&keys, &mut out, |id, row| {
                row.fill(7.);
                ensure!(id != 24, "bad row");
                Ok(())
            })
            .is_err());
        assert!(rows.slots.is_empty());
        rows.gather(&keys, &mut out, |id, row| {
            row.fill(id as f32);
            Ok(())
        })?;
        assert_eq!(&out[48..50], &[24., 24.]);
        Ok(())
    }
    #[test]
    fn bounded_replacement_and_failed_load() {
        let mut r = Rows::new(2, 1).unwrap();
        assert_eq!(
            r.get(1, |row| {
                row.fill(2.);
                Ok(())
            })
            .unwrap(),
            [2., 2.]
        );
        assert_eq!(r.get(1, |_| panic!()).unwrap(), [2., 2.]);
        assert!(r.get(2, |_| anyhow::bail!("failed")).is_err());
        r.get(1, |row| {
            row.fill(1.);
            Ok(())
        })
        .unwrap();
        assert_eq!((r.hits, r.misses), (1, 3));
    }
}
