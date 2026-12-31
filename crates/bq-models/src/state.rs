// SPDX-License-Identifier: Apache-2.0
// Storage geometry follows Splash 1.9.3 model/StateLayout and ops/PagedKv.
//! Each lane owns its mutable tail. Completed 32-token pages are immutable
//! and can be shared with prefix snapshots. Sliding layers keep a separate
//! allocation, so a long request releases their expired history.
use crate::{
    abi::*,
    descriptor::{Descriptor, Layout},
    gpu::{Buf, Compute, Gpu, Kernel},
};
use anyhow::{ensure, Result};
use bq_core::Family;
pub(crate) mod cold;
pub(crate) const PAGE: usize = 32;
pub(crate) const WINDOW: usize = 2048;
pub(crate) const ALIGN: usize = 16384;
pub(crate) const MAX_LANES: usize = 64;
pub(crate) const VERIFY: usize = 16;
pub(crate) const CHUNK: usize = 2048;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    pub model: Layout,
    pub tiled_heads: bool,
    pub kv: &'static str,
    pub layer_page: usize,
    pub full: usize,
    pub sliding: usize,
    pub index_page: usize,
    pub base: usize,
    pub window: usize,
    pub conv: usize,
    pub recurrent: usize,
    pub gdn: usize,
    pub cell: usize,
    pub tape: usize,
    pub draft_tensor: usize,
    pub draft_layers: usize,
    pub draft_window: usize,
    pub bf16_state: bool,
    pub compact: bool,
}

impl Geometry {
    pub fn history(self) -> usize {
        match self.model.family {
            Family::Muse => 2047,
            Family::Flint => 512,
            Family::Inkling => 1023,
            _ => 0,
        }
    }
    pub fn window_format(self) -> &'static str {
        if self.kv == "q4" {
            "bf16"
        } else {
            self.kv
        }
    }
    pub fn sliding_layer(family: Family, i: usize) -> bool {
        match family {
            Family::Muse => i % 4 != 3,
            Family::Flint => (2..48).contains(&i) && i % 4 != 1,
            Family::Inkling => i % 6 != 5,
            _ => false,
        }
    }
    pub fn new(d: &Descriptor, kv: u8, bf16_state: bool) -> Result<Self> {
        let mut s = d.shape;
        if let Some(plan) = &d.repeat {
            s.layers = plan.last(s.layers);
        }
        let (kv, element) = match kv {
            1 => ("q8", s.dim + 4),
            2 => ("bf16", s.dim * 2),
            3 if s.family == Family::Qwen4 => ("nvfp4", s.dim / 2 + s.dim / 16),
            4 if s.family == Family::Muse => ("q4", s.dim / 2 + s.dim / 32 * 4),
            _ => anyhow::bail!("unsupported KV format for {}", s.family.name()),
        };
        let layer_page = 2 * PAGE * s.kv * element;
        let (full, sliding, gdn) = match s.family {
            Family::Inkling | Family::Flint | Family::Muse => {
                let window = (0..s.layers)
                    .filter(|&i| Self::sliding_layer(s.family, i))
                    .count();
                (s.layers - window, window, 0)
            }
            Family::Nemo => (8, 0, 32),
            _ if s.family.is_qwen() => (s.layers / 4, 0, s.layers * 3 / 4),
            _ => (s.layers, 0, 0),
        };
        let index_page = if s.hyper() {
            PAGE / 4 * 128 * 2
        } else if s.family == Family::Nemo {
            PAGE * 132
        } else {
            0
        };
        let base = full * layer_page;
        let window = sliding
            * if kv == "q4" {
                4 * PAGE * s.kv * s.dim
            } else {
                layer_page
            };
        let heads = s.gdn_heads();
        let (channels, values, layer_tape) = if s.family == Family::Nemo {
            (16896, 24 * 64 * 128, 989184)
        } else {
            (
                (32 + heads) * 128,
                heads * 128 * 128,
                VERIFY * ((48 + 2 * heads) * 128 * 2 + heads * 10),
            )
        };
        let conv = if gdn > 0 {
            (3 * channels * 2usize).next_multiple_of(ALIGN)
        } else {
            0
        };
        let recurrent = values * if bf16_state { 2 } else { 4 };
        let aux = if s.hyper() {
            s.hidden * 4 * 9 * 2 + full * 3 * 128 * 2
        } else if s.family == Family::Inkling {
            3 * s.layers * (2 * s.hidden + 2048) * 2
        } else {
            0
        };
        let cell = ((conv + recurrent) * gdn + aux).next_multiple_of(ALIGN);
        let tape = (gdn * layer_tape).next_multiple_of(ALIGN);
        Ok(Self {
            model: s,
            tiled_heads: d.target == "gguf",
            kv,
            layer_page,
            full,
            sliding,
            index_page,
            base,
            window,
            conv,
            recurrent,
            gdn,
            cell,
            tape,
            draft_tensor: d.draft.kv * WINDOW * 128 * 2,
            draft_layers: d.draft.layers,
            draft_window: WINDOW * (s.hidden / 2 + s.hidden / 64 * 4),
            bf16_state,
            compact: false,
        })
    }
    pub fn code_bytes(self) -> usize {
        let values = self.recurrent / if self.bf16_state { 2 } else { 4 };
        (values + values / 16).next_multiple_of(ALIGN)
    }
    pub fn cached(self) -> usize {
        if self.compact {
            self.cell - (self.recurrent - self.code_bytes()) * self.gdn
        } else {
            self.cell.max(ALIGN)
        }
    }

    /// The DFlash context ring stores the codes for all slots followed
    /// by a separate scale/minimum plane. Both use absolute row % WINDOW.
    fn copy_window(self, dst: &Buf, src: &Buf, start: usize, end: usize) {
        if end.saturating_sub(start) >= WINDOW {
            dst.copy_from(src, self.draft_window);
            return;
        }
        let mut at = start;
        let codes = self.model.hidden / 2;
        let scales = self.model.hidden / 64 * 4;
        while at < end {
            let slot = at % WINDOW;
            let rows = (end - at).min(WINDOW - slot);
            for (base, stride) in [(0, codes), (WINDOW * codes, scales)] {
                let offset = base + slot * stride;
                dst.at(offset).copy_from(&src.at(offset), rows * stride);
            }
            at += rows;
        }
    }
    /// Compress only the recurrent matrices. Convolution and auxiliary
    /// states retain their exact bits on either side of the coded region.
    fn transcode(self, gpu: &Gpu, src: &Buf, dst: &Buf, encode: bool) -> Result<()> {
        let prefix = self.conv * self.gdn;
        let suffix = self.cell - self.aux();
        dst.copy_from(src, prefix);
        if suffix != 0 {
            let short = self.cached() - suffix;
            let (a, b) = if encode {
                (self.aux(), short)
            } else {
                (short, self.aux())
            };
            dst.at(b).copy_from(&src.at(a), suffix);
        }
        let values = self.recurrent / if self.bf16_state { 2 } else { 4 };
        let name = if encode {
            "state_quantize"
        } else {
            "state_dequantize"
        };
        let suffix = if self.bf16_state { "_bf16_state" } else { "" };
        let args = StateCodecParams {
            state_layer_bytes: self.recurrent as u64,
            codes_layer_bytes: self.code_bytes() as u64,
            scales_offset: values as u64,
            threads_per_layer: (values / 16) as u32,
            padding: 0,
        };
        gpu.run(|p| {
            p.call(
                format!("{name}{suffix}").as_str(),
                ((values / 16).div_ceil(256), self.gdn),
                256,
                &[&src.at(prefix), &dst.at(prefix)],
                &args,
            )
        })
    }
    pub fn aux(self) -> usize {
        (self.conv + self.recurrent) * self.gdn
    }
    pub fn base_bytes(self) -> usize {
        if self.index_page == 0 {
            self.base
        } else {
            self.base.next_multiple_of(ALIGN) + self.index_page * self.full
        }
    }
    pub fn lane_bytes(self) -> usize {
        2 * (self.cell + self.tape).max(ALIGN)
            + self.draft_layers * 2 * self.draft_tensor
            + self.draft_window
    }
    pub fn kv_layer(self, layer: usize) -> SplashKvLayer {
        SplashKvLayer {
            extent_pages: 1,
            offset: (layer * self.layer_page) as u32,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Page {
    pub cold: Option<std::rc::Rc<cold::ColdPage>>,
    pub base: Buf,
    pub window: Option<Buf>,
}
impl Page {
    pub fn new(gpu: &Gpu, g: Geometry, window: bool) -> Result<Self> {
        let base = Self::aligned(gpu, g.base_bytes(), g.index_page != 0)?;
        Ok(Self {
            base,
            cold: None,
            window: (window && g.window > 0)
                .then(|| gpu.alloc(g.window))
                .transpose()?,
        })
    }
    fn aligned(gpu: &Gpu, bytes: usize, aligned: bool) -> Result<Buf> {
        let mut base = gpu.alloc(bytes)?;
        // The block index uses the low 14 bits for an extent-local page
        // number. For one-page extents this must be zero.
        if aligned && base.address() % ALIGN as u64 != 0 {
            drop(base);
            let buf = gpu.alloc(bytes + ALIGN - 1)?;
            let offset = buf.address().wrapping_neg() as usize & (ALIGN - 1);
            base = buf.view(offset, bytes);
        }
        Ok(base)
    }
}

pub(crate) struct Snapshot {
    pub pages: Vec<Page>,
    pub cell: Buf,
    pub window: Buf,
}
impl Snapshot {
    pub fn pack(mut self, gpu: &Gpu, g: Geometry) -> Result<Self> {
        if g.compact {
            let codes = gpu.alloc(g.cached())?;
            g.transcode(gpu, &self.cell, &codes, true)?;
            self.cell = codes;
        }
        Ok(self)
    }
}

pub(crate) struct State {
    pub geom: Geometry,
    pub pages: Vec<Page>,
    pub through: usize,
    pub tables: [Buf; 3],
    cells: [Buf; 2],
    initial: Option<Buf>,
    expired: usize,
    active: usize,
    pub pending: u32,
    pub draft: Buf,
    pub window: Buf,
}

impl State {
    pub fn new(gpu: &Gpu, g: Geometry, context: usize) -> Result<Self> {
        let bytes = (context + VERIFY).div_ceil(PAGE) * 8;
        let cell = (g.cell + g.tape).max(ALIGN);
        Ok(Self {
            geom: g,
            pages: Vec::new(),
            through: cold::DENSE,
            tables: [gpu.alloc(bytes)?, gpu.alloc(bytes)?, gpu.alloc(bytes)?],
            cells: [gpu.alloc(cell)?, gpu.alloc(cell)?],
            initial: None,
            expired: 0,
            active: 0,
            pending: 0,
            draft: gpu.alloc(2 * g.draft_layers * g.draft_tensor)?,
            window: gpu.alloc(g.draft_window)?,
        })
    }
    pub fn current(&self) -> &Buf {
        self.initial.as_ref().unwrap_or(&self.cells[self.active])
    }
    pub fn next(&self) -> &Buf {
        &self.cells[1 - self.active]
    }
    pub fn advance(&mut self, path: u32) {
        self.initial = None;
        self.active = 1 - self.active;
        self.pending = path;
    }
    pub fn ring(&self, layer: usize) -> [Buf; 2] {
        let n = self.geom.draft_tensor;
        [
            self.draft.view(layer * 2 * n, n),
            self.draft.view((layer * 2 + 1) * n, n),
        ]
    }
    pub fn reserve(&mut self, gpu: &Gpu, start: usize, rows: usize) -> Result<()> {
        self.expire(start);
        let end = (start + rows).div_ceil(PAGE);
        ensure!(end <= self.tables[0].len / 8, "KV context exceeded");
        while self.pages.len() < end {
            self.pages.push(Page::new(gpu, self.geom, true)?);
            self.refresh_page(self.pages.len() - 1);
        }
        Ok(())
    }
    pub fn expire(&mut self, start: usize) {
        if self.geom.sliding > 0 {
            let expired = start.saturating_sub(self.geom.history()) / PAGE;
            for i in self.expired..expired {
                self.pages[i].window = None;
                self.tables[1].write_at(i * 8, &[0u64]);
            }
            self.expired = expired;
        }
    }
    pub fn refresh_page(&self, i: usize) {
        let g = self.geom;
        let page = &self.pages[i];
        let addr = page.base.address();
        self.tables[0].write_at(i * 8, &[if page.cold.is_none() { addr } else { 0 }]);
        if g.window > 0 {
            self.tables[1].write_at(i * 8, &[page.window.as_ref().map_or(0, Buf::address)]);
        }
        if g.index_page > 0 {
            let start = if page.cold.is_some() {
                0
            } else {
                g.base.next_multiple_of(ALIGN) as u64
            };
            self.tables[2].write_at(i * 8, &[addr + start]);
        }
    }
    /// Keep the committed part of a snapshot's draft history. The GPU
    /// writes only the rows of the current chunk or verification path.
    /// A short chunk may itself start at a restored prefix.
    pub fn save_history(&self, window: &Buf, pos: usize, at: usize) {
        self.geom
            .copy_window(window, &self.window, at.saturating_sub(WINDOW), pos);
    }
    pub fn capture(&self, gpu: &Gpu, pos: usize, at: usize) -> Result<Snapshot> {
        ensure!(
            pos < at && at.is_multiple_of(PAGE) && at / PAGE <= self.pages.len(),
            "invalid cache boundary"
        );
        let pages = self.sealed_pages(at);
        let window = gpu.alloc(self.window.len)?;
        self.save_history(&window, pos, at);
        Ok(Snapshot {
            pages,
            cell: gpu.alloc(self.geom.cell.max(ALIGN))?,
            window,
        })
    }
    pub fn sealed_pages(&self, at: usize) -> Vec<Page> {
        let mut pages = self.pages[..at / PAGE].to_vec();
        for p in pages
            .iter_mut()
            .take(at.saturating_sub(self.geom.history()) / PAGE)
        {
            p.window = None;
        }
        pages
    }
    pub fn restore(&mut self, gpu: &Gpu, s: &Snapshot) -> Result<()> {
        self.pages.clone_from(&s.pages);
        self.through = self
            .pages
            .iter()
            .rposition(|p| p.cold.is_some())
            .map_or(cold::DENSE, |i| i + 1);
        self.active = 0;
        self.pending = 0;
        self.expired = 0;
        self.initial = None;
        // Prompt kernels only read the incoming state. Hold the snapshot
        // through the first command and write into our own other cell.
        // A decode step always uses the lane's private cells and tape.
        if self.geom.compact {
            self.geom.transcode(gpu, &s.cell, self.current(), false)?;
        } else {
            self.initial = Some(s.cell.clone());
        }
        self.geom
            .copy_window(&self.window, &s.window, 0, s.pages.len() * PAGE);
        for i in 0..self.pages.len() {
            self.refresh_page(i);
        }
        Ok(())
    }
    pub fn retire(&mut self) {
        self.initial = None;
        self.expired = 0;
        self.pages.clear();
        self.through = cold::DENSE;
    }
    pub fn reset(&mut self) {
        self.pending = 0;
        self.active = 0;
        self.current().view(0, self.geom.cell.max(ALIGN)).clear();
        self.window.clear();
    }
    fn declare(&self, p: &Compute<'_>) {
        p.persistent(self.tables.iter().chain(&self.initial), false);
        let pages = self
            .pages
            .iter()
            .flat_map(|page| std::iter::once(&page.base).chain(&page.window));
        p.persistent(
            pages.chain(&self.cells).chain(std::iter::once(&self.draft)),
            true,
        );
    }
}

/// An optional capture sits on a full page within a prompt chunk. A verify
/// lane has a row bound (not a prediction count) and no capture.
pub(crate) struct Sequence<'a> {
    pub state: &'a State,
    pub pos: usize,
    pub first: usize,
    pub rows: usize,
    pub capture: Option<(usize, &'a Snapshot)>,
    pub rotary: usize,
}

pub(crate) struct Batch<'a> {
    pub seq: Vec<Sequence<'a>>,
    pub skip: usize,
    pub n: usize,
    pub decode: bool,
    pub bound: usize,
    pub layout: Buf,
    pub tree: Buf,
    pub ids: Buf,
    pub paths: Buf,
    pub pages: Buf,
    pub sliding: Buf,
    pub indices: Buf,
    pub cells: Buf,
    pub inputs: Buf,
    pub rings: Vec<Buf>,
    pub gdn: Buf,
    pub aux: Buf,
    pub aux_in: Buf,
    pub index_commit: Buf,
}

pub(crate) struct Storage {
    pub layout: Buf,
    pub tree: Buf,
    pub ids: Buf,
    pub paths: Buf,
    addresses: Buf,
}

impl Storage {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            layout: gpu.alloc(MAX_LANES * 8)?,
            tree: gpu.alloc(CHUNK * 8)?,
            ids: gpu.alloc(CHUNK * 4)?,
            paths: gpu.alloc(MAX_LANES * 4)?,
            addresses: gpu.alloc(128 << 10)?,
        })
    }
    pub fn batch<'a>(
        &self,
        seq: Vec<Sequence<'a>>,
        decode: bool,
        n: usize,
        bound: usize,
    ) -> Batch<'a> {
        self.build(seq, decode, n, bound, true)
    }
    /// A pre-encoded verification can already be reading the lane
    /// addresses. Recreate its views without rewriting the live table.
    pub fn tree_batch<'a>(
        &self,
        seq: Vec<Sequence<'a>>,
        n: usize,
        bound: usize,
        publish: bool,
    ) -> Batch<'a> {
        self.build(seq, true, n, bound, publish)
    }
    fn build<'a>(
        &self,
        seq: Vec<Sequence<'a>>,
        decode: bool,
        n: usize,
        bound: usize,
        publish: bool,
    ) -> Batch<'a> {
        let g = seq[0].state.geom;
        let mut offset = 0;
        let mut table = |f: &dyn Fn(&State, &mut Vec<u64>)| {
            let mut entries = Vec::with_capacity(seq.len() * 4);
            for s in &seq {
                f(s.state, &mut entries);
            }
            let bytes = entries.len() * 8;
            let table = self.addresses.view(offset, bytes);
            if publish {
                table.write(&entries);
            }
            offset += bytes.next_multiple_of(16);
            table
        };
        let pages = table(&|s, v| v.push(s.tables[0].address()));
        let sliding = table(&|s, v| v.push(s.tables[1].address()));
        let indices = table(&|s, v| v.push(s.tables[2].address()));
        let cells = table(&|s, v| v.extend([s.current().address(), s.next().address()]));
        let inputs = table(&|s, v| v.push(s.current().address()));
        let gdn = table(&|s, v| {
            let (a, b) = (s.current().address(), s.next().address());
            v.extend([a, b, a + g.cell as u64, b + g.cell as u64]);
        });
        let aux = table(&|s, v| {
            v.extend([
                s.current().address() + g.aux() as u64,
                s.next().address() + g.aux() as u64,
            ])
        });
        let aux_in = table(&|s, v| v.push(s.current().address() + g.aux() as u64));
        let index_commit = table(&|s, v| {
            v.extend([
                s.current().address() + g.aux() as u64,
                s.next().address() + g.aux() as u64,
                s.tables[2].address(),
            ])
        });
        let rings = (0..g.draft_layers)
            .map(|layer| {
                table(&|s, v| {
                    let a = s.draft.address() + (layer * 2 * g.draft_tensor) as u64;
                    v.extend([a, a + g.draft_tensor as u64]);
                })
            })
            .collect();
        if !decode {
            for (i, lane) in seq.iter().enumerate() {
                self.layout.write_at(
                    i * 8,
                    &[SplashLaneRows {
                        first: lane.first as u32,
                        rows: lane.rows as u32,
                    }],
                );
            }
        }
        Batch {
            seq,
            skip: 0,
            n,
            decode,
            bound,
            layout: self.layout.clone(),
            tree: self.tree.clone(),
            ids: self.ids.clone(),
            paths: self.paths.clone(),
            pages,
            sliding,
            indices,
            cells,
            inputs,
            rings,
            gdn,
            aux,
            aux_in,
            index_commit,
        }
    }
}

impl Batch<'_> {
    pub fn spilled(&self) -> bool {
        self.seq.iter().any(|l| l.state.through > cold::DENSE)
    }
    pub fn lanes(&self) -> usize {
        self.seq.len()
    }
    pub fn geom(&self) -> Geometry {
        self.seq[0].state.geom
    }
    pub fn declare(&self, p: &Compute<'_>) {
        for lane in &self.seq {
            lane.state.declare(p);
        }
    }
    pub fn positions(&self) -> [u32; MAX_LANES] {
        let mut v = [0; MAX_LANES];
        for (dst, s) in v.iter_mut().zip(&self.seq) {
            *dst = s.pos as u32;
        }
        v
    }
    pub fn commit_kv(&self, p: &mut Compute<'_>) -> Result<()> {
        let g = self.geom();
        let args = SplashKvPathCommitParams {
            extent_pages: 1,
            committed_tokens: self.positions(),
        };
        if g.model.family == Family::Nemo {
            let name = format!("token_attention_commit_{}", g.kv);
            let grid = (g.full, self.lanes());
            p.call(
                Kernel::from(name.as_str()).extra(&[&self.pages]),
                grid,
                256,
                &[&self.paths],
                &args,
            )?;
            return p.call(
                Kernel::from("token_index_commit").extra(&[&self.indices]),
                grid,
                128,
                &[&self.paths],
                &TokenIndexCommitParams {
                    index_layer_bytes: g.index_page as u32,
                    first_position: self.positions(),
                },
            );
        }
        let (prefix, suffix) = match g.model.family {
            Family::Inkling => ("relative_attention", ""),
            Family::Qwen4 | Family::FlashNext => ("attention", "_kv2_vt"),
            Family::Qwen36Moe | Family::Qwen35Moe => ("attention", "_kv2_g8"),
            Family::Flint => ("attention", "_kv4_d128"),
            Family::Muse => ("attention", "_kv2_d128"),
            _ => ("attention", ""),
        };
        for (regions, tables, format) in [
            (g.full, &self.pages, g.kv),
            (g.sliding, &self.sliding, g.window_format()),
        ] {
            let name = format!("{prefix}_{format}_commit{suffix}");
            if regions > 0 {
                p.call(
                    Kernel::from(name.as_str()).extra(&[tables]),
                    (regions * g.model.kv, self.lanes()),
                    g.model.dim,
                    &[&self.paths],
                    &args,
                )?;
            }
        }
        Ok(())
    }
}
