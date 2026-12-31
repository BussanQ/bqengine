// SPDX-License-Identifier: Apache-2.0
// Based on Splash 1.9.3 ExpertStore and MoE expert loading.
//! File-backed expert banks. A slot holds all projections of one routed
//! expert. Banks with identical plane geometry share one LRU. The router
//! produces a compact, expert-ordered tile list before any CPU read.
use super::{upload, Block, Encoding, Mode, Plan, Source, Weight, FORMATS};
use crate::{
    abi::*,
    descriptor::Layout,
    gpu::{Buf, Compute, Gpu, Kernel},
};
use anyhow::{ensure, Context, Result};
use bq_core::Family;
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap},
    rc::Rc,
};

pub(super) const NAMES: [&str; 3] = ["gate", "up", "down"];
const PAGE: usize = 16384;
const TRELLIS: u32 = 1 << 31;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Kind([u32; 3]);
impl Kind {
    fn of(block: &Block<'_>, quant: bool) -> Result<Option<Self>> {
        if !block.0.contains_key("down") {
            return Ok(None);
        }
        let mut ids = [u32::MAX; 3];
        for (i, k) in NAMES.iter().enumerate() {
            if let Some(section) = block.0.get(*k) {
                let enc = section.parts[0].encoding;
                ids[i] = if let Encoding::Trellis(code) = enc {
                    TRELLIS | code
                } else if quant && matches!(enc, Encoding::Bf16 | Encoding::F16) {
                    6
                } else {
                    enc.packed(section.cols)?
                };
            }
        }
        Ok(Some(Self(ids)))
    }
    fn params(self, s: Layout, slots: usize) -> MoeExpertLoadParams {
        let h = if s.family == Family::Nemo {
            768
        } else {
            s.hidden
        };
        let mut args = MoeExpertLoadParams {
            floor_slots: slots as u32,
            chunk_slots: slots as u32,
            source_planes: 1,
            first_projection: u32::from(self.0[0] == u32::MAX),
            ..Default::default()
        };
        for (i, &id) in self.0.iter().enumerate() {
            if id == u32::MAX {
                continue;
            }
            let (rows, cols) = if i == 2 { (h, s.inner) } else { (s.inner, h) };
            if id & TRELLIS != 0 {
                let code = id & !TRELLIS;
                args.projections[i] = MoeExpertLoadProjection {
                    rows: rows as u32,
                    columns: cols as u32,
                    row_bytes: cols as u32 / 64 * code,
                    trellis_code: code,
                    slot_bytes: super::trellis::sizes(rows, cols, code),
                    ..Default::default()
                };
                continue;
            }
            let f = FORMATS[id as usize];
            let groups = rows * cols / 32;
            args.projections[i] = MoeExpertLoadProjection {
                format: id,
                rows: rows as u32,
                columns: cols as u32,
                row_bytes: (cols / f.block * f.bytes) as u32,
                slot_bytes: [
                    (groups * f.first) as u64,
                    (groups * f.second) as u64,
                    (groups / f.groups * f.meta) as u64,
                ],
                ..Default::default()
            };
        }
        args
    }
    fn sizes(self, s: Layout) -> (usize, usize) {
        let p = self.params(s, 0);
        let mut plane = 0;
        let mut raw = 0;
        for a in p.projections {
            plane += a.slot_bytes.iter().sum::<u64>() as usize;
            raw += a.rows as usize * a.row_bytes as usize;
        }
        (plane, raw)
    }
}

#[derive(Default)]
pub(crate) struct Stats {
    hits: Cell<u64>,
    reads: Cell<u64>,
}
impl Stats {
    pub fn counters(&self) -> (u64, u64) {
        (self.hits.get(), self.reads.get())
    }
}

type Id = (usize, u32);
struct Slots {
    keys: Vec<Option<Id>>,
    priority: Vec<u64>,
    locations: HashMap<Id, usize>,
    epoch: u64,
}
impl Slots {
    fn new(n: usize) -> Self {
        Self {
            keys: vec![None; n],
            priority: vec![0; n],
            locations: HashMap::with_capacity(n),
            epoch: 0,
        }
    }
    /// Pin hits before selecting victims. A later hit of this same batch
    /// must never alias a newly populated slot.
    fn assign(&mut self, layer: usize, experts: &[u32], map: &mut [u32]) -> Vec<(u32, usize)> {
        self.epoch += 1;
        let mut absent = vec![];
        for &e in experts {
            if let Some(&slot) = self.locations.get(&(layer, e)) {
                self.priority[slot] = self.epoch;
                map[e as usize] = slot as u32;
            } else {
                absent.push((e, 0));
            }
        }
        if absent.is_empty() {
            return absent;
        }
        let mut candidates: Vec<_> = self
            .priority
            .iter()
            .enumerate()
            .filter_map(|(i, &at)| (at < self.epoch).then_some((at, i)))
            .collect();
        if candidates.len() > absent.len() {
            candidates.select_nth_unstable(absent.len());
        }
        debug_assert!(candidates.len() >= absent.len());
        for ((e, slot), (_, victim)) in absent.iter_mut().zip(candidates) {
            let key = (layer, *e);
            if let Some(old) = self.keys[victim].replace(key) {
                self.locations.remove(&old);
            }
            self.locations.insert(key, victim);
            self.priority[victim] = self.epoch;
            map[*e as usize] = victim as u32;
            *slot = victim;
        }
        absent
    }
}

struct Pool {
    storage: Buf,
    params: MoeExpertLoadParams,
    offsets: [usize; 3],
    slots: RefCell<Slots>,
    groups: usize,
    raw_bytes: usize,
}
impl Pool {
    fn new(gpu: &Gpu, s: Layout, kind: Kind, count: usize) -> Result<Self> {
        let params = kind.params(s, count);
        let mut offsets = [0; 3];
        let (mut bytes, mut groups) = (0, 0);
        for (i, a) in params.projections.iter().enumerate() {
            offsets[i] = bytes;
            bytes += a.slot_bytes.iter().sum::<u64>() as usize * count;
            groups = groups.max(a.rows as usize / 64 * (a.columns as usize).div_ceil(1024));
        }
        let (_, raw_bytes) = kind.sizes(s);
        Ok(Self {
            storage: gpu.alloc(bytes)?,
            params,
            offsets,
            slots: RefCell::new(Slots::new(count)),
            groups,
            raw_bytes,
        })
    }
    fn view(&self, i: usize) -> Weight {
        let spec = self.params.projections[i];
        let count = self.params.floor_slots as usize;
        let [first, second, meta] = spec.slot_bytes.map(|x| x as usize * count);
        let start = self.offsets[i];
        let data = self.storage.view(start, first);
        let metadata = self.storage.view(start + first + second, meta);
        let (mode, format) = if spec.trellis_code != 0 {
            (Mode::Trellis, spec.trellis_code)
        } else {
            (Mode::Planes, spec.format)
        };
        Weight {
            cols: spec.columns as usize,
            rows: spec.rows as usize * count,
            mode,
            signs: None,
            update: None,
            format,
            data,
            second: if second == 0 {
                metadata.clone()
            } else {
                self.storage.view(start + first, second)
            },
            meta: metadata,
        }
    }
}

struct Stage {
    bytes: Buf,
    offsets: Buf,
    destinations: Buf,
    map: Buf,
    cache_files: bool,
    stats: Rc<Stats>,
}
pub(crate) struct Bank {
    source: Rc<Source>,
    shape: Layout,
    index: usize,
    stage: Rc<Stage>,
    pool: Rc<Pool>,
}

pub(crate) struct Stores {
    pub banks: Vec<Option<Bank>>,
    pub stats: Rc<Stats>,
}
fn expert_limit(explicit: u64, free: usize, minimum: usize, preferred_kv: usize) -> usize {
    if explicit != 0 {
        (explicit as usize).min(free)
    } else {
        free.saturating_sub(preferred_kv).max(minimum).min(free)
    }
}

impl Plan<'_> {
    /// An explicit budget is a ceiling for slots plus staging. Automatic
    /// mode leaves space for request lanes, scratch and one upload.
    pub fn stores(
        &self,
        gpu: &Gpu,
        shape: Layout,
        src: Rc<Source>,
        options: &crate::Options,
        reserve: usize,
        preferred_kv: usize,
    ) -> Result<Option<Stores>> {
        let quant = options.quantize_f16;
        let mut kinds = BTreeMap::new();
        let mut layouts = Vec::new();
        let mut all = 0usize;
        let mut max_raw = 0;
        let mut minimum = 0;
        for b in &self.layers {
            let kind = Kind::of(b, quant)?;
            if let Some(k) = kind {
                let (bytes, raw) = k.sizes(shape);
                if !kinds.contains_key(&k) {
                    minimum += bytes.next_multiple_of(PAGE);
                }
                all += bytes * shape.experts;
                max_raw = max_raw.max(raw);
                *kinds.entry(k).or_insert(0usize) += shape.experts;
            }
            layouts.push(kind);
        }
        if all == 0 || options.expert_bytes == u64::MAX {
            return Ok(None);
        }
        let mut other = 0;
        for b in std::iter::once(&self.head).chain(&self.layers) {
            let expert = b.0.contains_key("ffn_gate_inp.weight");
            for (name, s) in &b.0 {
                if expert && NAMES.contains(&name.as_str()) {
                    continue;
                }
                let n = match s.mode {
                    Mode::F32 => s.rows * s.cols * 4,
                    Mode::Trellis => {
                        s.parts[0].encoding.stride(s.cols)? * s.rows
                            + (s.cols + s.rows) / 8
                            + 4 * s.rows
                    }
                    Mode::Bf16 => s.rows * s.cols * 2,
                    _ => {
                        let f = FORMATS[s.parts[0].encoding.packed(s.cols)? as usize];
                        s.rows.next_multiple_of(64)
                            * (s.cols / 32)
                            * (f.first + f.second + f.meta.div_ceil(f.groups))
                    }
                };
                other += n.next_multiple_of(PAGE);
            }
        }
        let free = gpu
            .memory
            .budget
            .saturating_sub(gpu.memory.used.get() + reserve + other);
        let fixed = 3 * PAGE;
        let floor = fixed + minimum + max_raw.next_multiple_of(PAGE);
        let limit = expert_limit(options.expert_bytes, free, floor, preferred_kv);
        if limit >= all && free >= all + max_raw * shape.experts {
            return Ok(None);
        }
        ensure!(
            limit >= floor,
            "expert cache needs at least {} MiB for staging and one slot per format",
            (fixed + minimum + max_raw).div_ceil(1 << 20)
        );
        let staging = (limit - fixed - minimum)
            .min((limit / 6).clamp(max_raw, (128 << 20).max(max_raw)))
            .next_multiple_of(PAGE);
        let available = limit.saturating_sub(fixed + staging + minimum);
        let stats = Rc::new(Stats::default());
        let stage = Rc::new(Stage {
            bytes: gpu.alloc(staging)?,
            offsets: gpu.alloc(shape.experts * 3 * 8)?,
            destinations: gpu.alloc(shape.experts * 4)?,
            map: gpu.alloc(shape.experts * 4)?,
            cache_files: options.expert_file_cache,
            stats: stats.clone(),
        });
        let mut pools = BTreeMap::new();
        for (kind, total) in kinds {
            let (slot, _) = kind.sizes(shape);
            let cap = (1 + available * total / all)
                .min(total)
                .min(gpu.max_buffer() / slot);
            ensure!(cap > 0, "one expert exceeds the device allocation limit");
            pools.insert(kind, Rc::new(Pool::new(gpu, shape, kind, cap)?));
        }
        let banks = layouts
            .into_iter()
            .enumerate()
            .map(|(index, kind)| {
                kind.map(|k| Bank {
                    source: src.clone(),
                    shape,
                    index,
                    stage: stage.clone(),
                    pool: pools[&k].clone(),
                })
            })
            .collect();
        Ok(Some(Stores { banks, stats }))
    }
}

impl Bank {
    pub fn capacity(&self) -> usize {
        self.pool.params.floor_slots as usize
    }
    pub fn slots(&self) -> &Buf {
        &self.stage.map
    }
    pub(super) fn weight(&self, index: usize) -> Weight {
        self.pool.view(index)
    }

    /// Supply the expert ids from a consecutive run of sorted tiles.
    /// No encoded command is allowed to see its staging bytes overwritten.
    pub fn load(&self, p: &mut Compute<'_>, experts: &[u32], addresses: &Buf) -> Result<()> {
        let pool = &self.pool;
        let stage = &self.stage;
        let mut map = [0u32; 512];
        let missing = pool
            .slots
            .borrow_mut()
            .assign(self.index, experts, &mut map);
        stage.map.write(&map[..self.shape.experts]);
        let stats = &stage.stats;
        stats
            .hits
            .set(stats.hits.get() + (experts.len() - missing.len()) as u64);
        stats.reads.set(stats.reads.get() + missing.len() as u64);
        if missing.is_empty() {
            return Ok(());
        }
        let b = super::target::expert_block(&self.source, self.shape, self.index)?;
        if pool.params.projections[0].trellis_code != 0 {
            // The route boundary has retired the last reader of these
            // slots. Decode the stripes straight into their final planes.
            let mut scratch = vec![];
            for (idx, key) in NAMES.iter().enumerate() {
                let w = pool.view(idx);
                let section = &b.0[*key];
                let rows = section.rows / self.shape.experts;
                for &(id, slot) in &missing {
                    let t = if section.parts.len() == 1 {
                        section.parts[0].range(id as usize * rows, rows)
                    } else {
                        section.parts[id as usize]
                    };
                    super::trellis::load_slot(t, &w, slot, &mut scratch)?;
                }
            }
            return Ok(());
        }
        let max = stage.bytes.len / pool.raw_bytes;
        for (i, loads) in missing.chunks(max).enumerate() {
            if i != 0 {
                p.boundary()?;
            }
            let mut offsets = Vec::with_capacity(3 * loads.len());
            let mut targets = Vec::with_capacity(loads.len());
            let mut at = 0;
            for &(id, slot) in loads {
                targets.push(slot as u32);
                for (index, key) in NAMES.iter().enumerate() {
                    offsets.push(at as u64);
                    let spec = pool.params.projections[index];
                    if spec.rows == 0 {
                        continue;
                    }
                    let section = &b.0[*key];
                    let t = if section.parts.len() == 1 {
                        section.parts[0].range(id as usize * spec.rows as usize, spec.rows as usize)
                    } else {
                        section.parts[id as usize]
                    };
                    let n = spec.row_bytes as usize * spec.rows as usize;
                    let raw = t.raw()?;
                    if t.encoding == Encoding::Nvfp4 {
                        stage.bytes.write_at(at, &upload::nvfp4(t, spec.format));
                    } else if spec.format == 6
                        && matches!(t.encoding, Encoding::Bf16 | Encoding::F16)
                    {
                        stage.bytes.write_at(
                            at,
                            &upload::to_q8(super::Rows::new(&raw, t.cols, t.rows, t.encoding)?)?,
                        );
                    } else {
                        ensure!(raw.len() == n, "streamed expert row length mismatch");
                        stage.bytes.write_at(at, &raw);
                    }
                    if !stage.cache_files {
                        t.release_hint();
                    }
                    at += n;
                }
            }
            stage.destinations.write(&targets);
            stage.offsets.write(&offsets);
            p.use_buffer(&pool.storage, true);
            p.call(
                Kernel::from("moe_expert_load").extra(&[addresses]),
                (
                    pool.groups,
                    loads.len(),
                    3 - pool.params.first_projection as usize,
                ),
                256,
                &[&stage.bytes, &stage.destinations, &stage.offsets],
                &pool.params,
            )
            .context("encoding expert load")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expert_limit_preserves_minimum_and_explicit_budgets() {
        assert_eq!(expert_limit(0, 100, 15, 60), 40);
        assert_eq!(expert_limit(0, 20, 15, 60), 15);
        assert_eq!(expert_limit(0, 10, 15, 60), 10);
        assert_eq!(expert_limit(90, 100, 15, 60), 90);
    }
    #[test]
    fn pins_existing_hits_before_eviction() {
        let mut cache = Slots::new(2);
        let mut map = [0; 4];
        assert_eq!(cache.assign(0, &[1, 2], &mut map).len(), 2);
        let kept = map[1];
        assert_eq!(cache.assign(0, &[0, 1], &mut map).len(), 1);
        assert_eq!(map[1], kept);
        assert_ne!(map[0], kept);
        assert_eq!(cache.assign(1, &[0, 1], &mut map).len(), 2);
        assert!(cache.assign(1, &[0, 1], &mut map).is_empty());
    }
}
