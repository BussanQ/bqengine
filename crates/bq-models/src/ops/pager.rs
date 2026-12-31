//! Rebind Qwen's page table for one attention layer. The indexer runs on
//! the resident keys, so a sparse split only faults in the pages its lists
//! actually reference. Current tokens and dense history remain in place.
use super::indexer::{Indexer, STRIDE};
use crate::{
    abi::SplashAttentionParams,
    gpu::{Buf, Compute, Gpu},
    state::{cold::DENSE, Batch, Geometry, PAGE, VERIFY},
};
use anyhow::{ensure, Result};
use std::collections::HashMap;

type Key = (u64, usize);
pub(super) struct Pager {
    buffer: Buf,
    slots: Vec<Option<Key>>,
    map: HashMap<Key, usize>,
    next: usize,
    scratch: Vec<u8>,
    table: Vec<u64>,
    blocks: Vec<u32>,
}

impl Pager {
    pub fn new(gpu: &Gpu, g: Geometry, slots: usize) -> Result<Self> {
        Ok(Self {
            buffer: gpu.alloc(slots * g.layer_page)?,
            slots: vec![None; slots],
            map: HashMap::new(),
            next: 0,
            scratch: vec![],
            table: vec![],
            blocks: vec![0; STRIDE],
        })
    }
    pub fn tiles(&self, through: usize) -> usize {
        if through.saturating_sub(DENSE) <= self.slots.len() {
            usize::MAX
        } else {
            self.slots.len() / (2 * STRIDE)
        }
    }
    /// A verification tree can attend to its earlier rows, so its tiles
    /// must never be split across dispatches. Prompt rows are contiguous.
    pub fn minimum(pages: usize) -> usize {
        pages.min(VERIFY / 4 * STRIDE)
    }

    pub fn stage(
        &mut self,
        p: &mut Compute<'_>,
        b: &Batch<'_>,
        layer: usize,
        index: &Indexer,
        args: &mut SplashAttentionParams,
        tiles: usize,
    ) -> Result<()> {
        p.boundary()?;
        let lane = &b.seq[args.first_sequence as usize];
        let s = lane.state;
        let seq = args.sequence[0];
        let width = s.geom.layer_page;
        let offset = (width * layer) as u64;
        self.table.clear();
        self.table.extend(s.pages.iter().map(|pg| {
            if pg.cold.is_some() {
                0
            } else {
                pg.base.address() + offset
            }
        }));
        let mut missing = vec![];
        let mut pinned = vec![false; self.slots.len()];
        let address = self.buffer.address();
        // Scan hits first. A miss must never evict a hit needed later in
        // this same command. The page id survives reuse of its file slot.
        if s.through > DENSE {
            ensure!(
                seq.block_stride as usize == STRIDE,
                "missing sparse attention list"
            );
            for j in seq.block_list as usize..seq.block_list as usize + tiles * 2 {
                let count = index.counts.get::<u32>(j) as usize;
                ensure!(count <= STRIDE, "invalid sparse attention count");
                if count == 0 {
                    continue;
                }
                index
                    .lists
                    .at(j * STRIDE * 4)
                    .read(&mut self.blocks[..count]);
                for &entry in &self.blocks[..count] {
                    // Eight row bits, then the index of a four-token block.
                    let n = (entry as usize >> 8) / (PAGE / 4);
                    ensure!(n < s.pages.len(), "invalid sparse attention page");
                    if self.table[n] != 0 {
                        continue;
                    }
                    let cold = s.pages[n].cold.as_ref().unwrap();
                    let key = (cold.id(), layer);
                    if let Some(&slot) = self.map.get(&key) {
                        pinned[slot] = true;
                        self.table[n] = address + (slot * width) as u64;
                    } else {
                        self.table[n] = u64::MAX;
                        missing.push((n, key, cold));
                    }
                }
            }
        }
        for (n, key, cold) in missing {
            let cap = pinned.len();
            let slot = (0..cap)
                .map(|i| (i + self.next) % cap)
                .find(|&i| !pinned[i])
                .ok_or_else(|| anyhow::anyhow!("sparse attention staging budget exceeded"))?;
            self.next = (slot + 1) % cap;
            pinned[slot] = true;
            if let Some(old) = self.slots[slot].take() {
                self.map.remove(&old);
            }
            cold.load(layer, &self.buffer, slot * width, &mut self.scratch)?;
            self.slots[slot] = Some(key);
            self.map.insert(key, slot);
            self.table[n] = address + (slot * width) as u64;
        }
        // Qwen has no sliding layers. Its second table is free between
        // boundaries and can address a different allocation per page.
        args.kv.offset = 0;
        s.tables[1].write(&self.table);
        p.use_buffer(&self.buffer, false);
        Ok(())
    }
}
