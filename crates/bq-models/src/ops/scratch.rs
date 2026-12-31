//! A projection, attention, or recurrent sublayer finishes before the
//! experts run. Reuse the large route buffers between these ordered
//! dispatches. Persistent tables and host-staged rows stay separate.
use super::Moe;
use crate::gpu::{Buf, Gpu};
use anyhow::Result;

pub(super) struct Scratch<'a> {
    gpu: &'a Gpu,
    slots: [Option<Buf>; 3],
}
impl<'a> Scratch<'a> {
    pub fn new(gpu: &'a Gpu, moe: Option<&Moe>) -> Self {
        let slots = moe
            .map(|m| m.scratch().map(|b| Some(b.clone())))
            .unwrap_or_default();
        Self { gpu, slots }
    }
    pub fn alloc(&mut self, bytes: usize) -> Result<Buf> {
        let Some(slot) = self
            .slots
            .iter_mut()
            .filter(|s| s.as_ref().is_some_and(|b| b.len >= bytes))
            .min_by_key(|s| s.as_ref().unwrap().len)
        else {
            return self.gpu.alloc(bytes);
        };
        let buf = slot.take().unwrap();
        let offset = bytes.next_multiple_of(256);
        if offset < buf.len {
            *slot = Some(buf.at(offset));
        }
        Ok(buf.view(0, bytes))
    }
}
