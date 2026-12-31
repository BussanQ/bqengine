//! Sparse KV backing store. Only immutable pages leave the device. Their
//! index keys remain addressable on the GPU. A separate authenticated
//! record for each attention layer lets a lookup read one layer at a time.
use super::{Geometry, Page, ALIGN};
use crate::gpu::{Buf, Gpu};
use anyhow::{anyhow, ensure, Result};
use ring::{
    aead,
    rand::{SecureRandom, SystemRandom},
};
use std::{cell::RefCell, fs::File, os::unix::fs::FileExt, path::Path, rc::Rc};

const OVERHEAD: usize = 16;
pub(crate) const DENSE: usize = 64;
pub(crate) const RECENT: usize = 64;

#[derive(Default)]
struct Slots {
    free: Vec<usize>,
    high: usize,
    serial: u64,
}

pub(crate) struct Journal {
    file: File,
    geometry: Geometry,
    slots: RefCell<Slots>,
    cipher: aead::LessSafeKey,
}

pub(crate) struct ColdPage {
    journal: Rc<Journal>,
    slot: usize,
    serial: u64,
}
fn nonce(id: u64, layer: usize) -> aead::Nonce {
    let mut value = [0u8; 12];
    value[..8].copy_from_slice(&id.to_le_bytes());
    value[8..].copy_from_slice(&(layer as u32).to_le_bytes());
    aead::Nonce::assume_unique_for_key(value)
}

impl Geometry {
    pub fn spill_bytes(self) -> u64 {
        (self.full * (self.layer_page + OVERHEAD)) as u64
    }
    pub fn index_bytes(self) -> usize {
        (self.index_page * self.full).next_multiple_of(ALIGN)
    }
}

impl Journal {
    pub fn new(dir: &Path, g: Geometry) -> Result<Rc<Self>> {
        let mut secret = [0u8; 32];
        SystemRandom::new()
            .fill(&mut secret)
            .map_err(|_| anyhow!("private KV key unavailable"))?;
        let key = aead::UnboundKey::new(&aead::AES_256_GCM, &secret)
            .map_err(|_| anyhow!("invalid KV key"))?;
        Ok(Rc::new(Self {
            file: tempfile::tempfile_in(dir)?,
            geometry: g,
            slots: RefCell::default(),
            cipher: aead::LessSafeKey::new(key),
        }))
    }
    pub fn bytes(&self) -> u64 {
        self.slots.borrow().high as u64 * self.geometry.spill_bytes()
    }
    pub fn extra(&self) -> u64 {
        if self.slots.borrow().free.is_empty() {
            self.geometry.spill_bytes()
        } else {
            0
        }
    }
    pub fn write(self: &Rc<Self>, gpu: &Gpu, full: &Page) -> Result<Page> {
        let g = self.geometry;
        ensure!(g.model.hyper() && full.cold.is_none(), "invalid KV spill");
        let base = Page::aligned(gpu, g.index_bytes(), true)?;
        base.copy_from(
            &full.base.at(g.base.next_multiple_of(ALIGN)),
            g.index_page * g.full,
        );
        let mut slots = self.slots.borrow_mut();
        slots.serial = slots
            .serial
            .checked_add(1)
            .ok_or_else(|| anyhow!("KV page id exhausted"))?;
        let slot = if let Some(n) = slots.free.pop() {
            n
        } else {
            slots.high += 1;
            slots.high - 1
        };
        let cold = Rc::new(ColdPage {
            journal: self.clone(),
            slot,
            serial: slots.serial,
        });
        drop(slots);
        let mut record = Vec::with_capacity(g.spill_bytes() as usize);
        for layer in 0..g.full {
            let start = record.len();
            record.resize(start + g.layer_page, 0);
            full.base
                .view(layer * g.layer_page, g.layer_page)
                .read(&mut record[start..]);
            let tag = self
                .cipher
                .seal_in_place_separate_tag(
                    nonce(cold.serial, layer),
                    aead::Aad::empty(),
                    &mut record[start..],
                )
                .map_err(|_| anyhow!("sealing sparse KV layer"))?;
            record.extend_from_slice(tag.as_ref());
        }
        self.file
            .write_all_at(&record, slot as u64 * g.spill_bytes())?;
        Ok(Page {
            base,
            window: None,
            cold: Some(cold),
        })
    }
}
impl ColdPage {
    pub fn id(&self) -> u64 {
        self.serial
    }
    pub fn load(
        &self,
        layer: usize,
        dst: &Buf,
        offset: usize,
        scratch: &mut Vec<u8>,
    ) -> Result<()> {
        self.read(layer, scratch)?;
        dst.write_at(offset, scratch);
        Ok(())
    }
    pub fn read(&self, layer: usize, scratch: &mut Vec<u8>) -> Result<()> {
        let g = self.journal.geometry;
        ensure!(layer < g.full, "invalid spill layer");
        let n = g.layer_page + OVERHEAD;
        scratch.resize(n, 0);
        let at = self.slot as u64 * g.spill_bytes() + (layer * n) as u64;
        self.journal.file.read_exact_at(scratch, at)?;
        self.journal
            .cipher
            .open_in_place(nonce(self.serial, layer), aead::Aad::empty(), scratch)
            .map_err(|_| anyhow!("sparse KV layer authentication failed"))?;
        scratch.truncate(g.layer_page);
        Ok(())
    }
}
impl Drop for ColdPage {
    fn drop(&mut self) {
        let mut slots = self.journal.slots.borrow_mut();
        slots.free.push(self.slot);
        if slots.free.len() == slots.high && self.journal.file.set_len(0).is_ok() {
            slots.free.clear();
            slots.high = 0;
        }
    }
}
