//! Internal encoder. A forward pass (multiple tokens and all layers) uses one
//! command buffer. No host round-trips for routing or intermediate activations.
mod gguf_tiles;
mod inkling_tiles;
mod qwen_tiles;
use crate::*;
use bq_formats::Weights;
use bq_tensor::{Kind, Matrix};
use objc2_metal::{MTLResidencySet, MTLResidencySetDescriptor};
use std::collections::HashMap;
use std::ptr::NonNull;

const SOURCE: &str = concat!(
    include_str!("../../../../kernels/qwen4/block.metal"),
    "\n",
    include_str!("../../../../kernels/qwen4/attention.metal"),
    "\n",
    include_str!("../../../../kernels/qwen4/index.metal"),
    "\n",
    include_str!("../../../../kernels/qwen4/draft.metal"),
    "\n",
    include_str!("../../../../kernels/qwen4/sampling.metal"),
    "\n",
    include_str!("../../../../kernels/quant/iq.metal"),
    "\n",
    include_str!("../../../../kernels/quant/batch.metal"),
    "\n",
    include_str!("../../../../kernels/quant/head.metal"),
    "\n",
    include_str!("../../../../kernels/quant/short.metal"),
    "\n",
    include_str!("../../../../kernels/quant/prefill.metal"),
    "\n",
    include_str!("../../../../kernels/quant/routed.metal")
);
const FUNCTIONS: &[&str] = &[
    "pack_ple",
    "float_norm",
    "draft_residual",
    "pack_head",
    "verify_head",
    "short_mm0",
    "short_mm8",
    "short_mm30",
    "prefill0",
    "prefill8_wide",
    "prefill8",
    "prefill30",
    "verify0",
    "verify8",
    "verify14",
    "verify30",
    "expert12",
    "expert13",
    "expert14",
    "route_init",
    "route_group",
    "routed12",
    "routed13",
    "routed14",
    "dense1",
    "dense2",
    "dense4",
    "dense8",
    "tap",
    "normalize",
    "hc_activate",
    "hc_mix",
    "inject",
    "ple_gate",
    "ple_add",
    "gdn_conv",
    "commit_taps",
    "remember_delta",
    "delta",
    "delta_gate",
    "route8",
    "swiglu",
    "moe_mix",
    "attention_pack",
    "index_pool",
    "index_queries",
    "check_lanes",
    "index_scores1",
    "index_scores8",
    "index_select",
    "attend256",
    "attend128",
    "merge_heads",
    "draft_kv",
    "draft_q",
    "draft_conv",
    "rank_logits",
    "sample_mass",
    "sample_token",
    "transition",
];

pub(super) struct Gpu {
    pub metal: Metal,
    pub activations: super::Activations,
    pub mapped_expert_bytes: std::cell::Cell<usize>,
    pub(super) inkling: bool,
    // Only immutable Qwen4 draft matrices and transition codebooks.
    // No scratch, KV or GGUF upload buffers may enter this set.
    draft_weights: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    tiles: Option<gguf_tiles::Scratch>,
    kernels: HashMap<&'static str, Pipeline>,
}

impl Gpu {
    #[cfg(test)]
    pub fn new(format: super::KvFormat) -> Result<Self> {
        Self::with_activations(format, super::Activations::Fp32)
    }
    pub fn with_activations(
        format: super::KvFormat,
        activations: super::Activations,
    ) -> Result<Self> {
        Self::for_model(format, activations, false)
    }
    pub(super) fn for_model(
        format: super::KvFormat,
        activations: super::Activations,
        inkling: bool,
    ) -> Result<Self> {
        let metal = Metal::for_projections(activations)?;
        let kv = if format == super::KvFormat::Bf16 {
            "#define BQ_KV_BF16\n"
        } else {
            ""
        };
        let source = format!(
            "{kv}#define BQ_RING {}\n#define BQ_SLOTS {}\n#define BQ_DRAFT_WINDOW {}\n\
             #define BQ_DRAFT_RING {}\n#define BQ_VOCAB {}u\n{SOURCE}",
            super::CONV_RING,
            8 * super::BATCH,
            super::DRAFT_WINDOW,
            super::DRAFT_RING,
            if inkling {
                super::inkling::VOCAB
            } else {
                super::VOCAB
            },
        );
        let source = if inkling {
            source + "\n" + super::inkling::SOURCE
        } else {
            source
        };
        let source = activations.source(&source);
        let kernels = autoreleasepool(|_| -> Result<_> {
            let library = metal
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(&source), None)
                .map_err(|e| anyhow!("compiling text kernels: {e:?}"))?;
            let mut kernels = HashMap::new();
            for &name in FUNCTIONS {
                kernels.insert(name, compile(&metal.device, &library, name)?);
            }
            if inkling {
                for &name in super::inkling::FUNCTIONS {
                    kernels.insert(name, compile(&metal.device, &library, name)?);
                }
            }
            kernels.insert("project", metal.project.clone());
            Ok(kernels)
        })?;
        let gpu = Self {
            metal,
            inkling,
            draft_weights: None,
            tiles: None,
            kernels,
            activations,
            mapped_expert_bytes: Default::default(),
        };
        let layout = gpu.floats(64)?;
        gpu.execute(1, |p| p.run("check_lanes", 1, &[&layout], &[]))?;
        let mut indices = [0.; 64];
        get(&layout, 0, &mut indices);
        ensure!(
            indices.iter().enumerate().all(|(i, &v)| v == i as f32),
            "unsupported Metal SIMD matrix lane layout"
        );
        Ok(gpu)
    }
    fn map_expert(&self, model: &Weights, name: &str) -> Result<Option<(Buffer, usize)>> {
        // SAFETY: this sysconf selector takes no pointers and has no side effects.
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
        let Some(pages) = model.tensor_pages(name, page)? else {
            return Ok(None);
        };
        let offset = pages.tensor_offset();
        if !offset.is_multiple_of(16) {
            return Ok(None);
        }
        let len = pages.bytes().len();
        self.metal.check_allocation(len)?;
        let ptr = NonNull::from(&pages.bytes()[0]).cast();
        // Metal copies this block. Its capture retains the immutable file map
        // until Metal releases the last reference, even after Session drops.
        let release = block2::RcBlock::new(move |_: NonNull<std::ffi::c_void>, _: usize| {
            let _keep_alive = &pages;
        });
        // SAFETY: the span is page aligned and backed entirely by one mmap.
        // Only routed weight slot zero uses this buffer, always as device const.
        // Nothing writes it, including when two views share a boundary page.
        let buffer = unsafe {
            self.metal
                .device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    ptr,
                    len,
                    MTLResourceOptions::StorageModeShared,
                    Some(&release),
                )
        };
        buffer
            .map(|b| Ok((self.metal.track_allocation(b)?, offset)))
            .transpose()
    }

    pub fn linear(&self, m: Matrix<'_>, rows: usize) -> Result<Linear> {
        self.project_weights(m, rows, None)
    }
    fn project_weights(
        &self,
        m: Matrix<'_>,
        rows: usize,
        mapped: Option<(Buffer, usize)>,
    ) -> Result<Linear> {
        if self.qwen_tiles()
            && (m.rows() != rows
                || (rows.is_multiple_of(64) && matches!(m.kind(), Kind::Q8_0 | Kind::Q6K))
                || (m.kind() == Kind::BF16 && m.cols() == 2048 && matches!(rows, 2048 | 8192)))
        {
            return self.pack_tiles(m, rows, mapped, false);
        }
        if self.inkling_tiles() && gguf_tiles::uses_planes(m, rows) {
            return self.pack_tiles(m, rows, mapped, false);
        }
        // The router is stored as F32 in the GGUF. Like Splash, narrow it
        // only when every coefficient has an exact BF16 representation.
        if self.tiles.is_some()
            && m.kind() == Kind::F32
            && matches!((m.rows(), m.cols()), (128, 2304) | (256, 2048))
            && rows == m.rows()
        {
            let words = m.bytes().as_chunks::<4>().0;
            ensure!(
                words.iter().all(|&v| f32::from_le_bytes(v).is_finite()),
                "nonfinite router"
            );
            if words.iter().all(|v| v[0] == 0 && v[1] == 0) {
                let data: Vec<_> = words
                    .iter()
                    .map(|w| u16::from_le_bytes([w[2], w[3]]))
                    .collect();
                return Ok(Linear {
                    data: self.metal.upload(&data)?,
                    offset: 0,
                    cols: m.cols() as u32,
                    rows: m.rows() as u32,
                    stride: m.cols() as u32 * 2,
                    kind: Kind::BF16,
                    packed_head: false,
                    planes: None,
                });
            }
        }
        let stride = u32::try_from(m.kind().stride(m.cols())?)?;
        let pack = match m.kind() {
            Kind::Q6K => Some("pack_head"),
            Kind::Iq4Xs if self.inkling => Some("ink_pack_vocab"),
            _ => None,
        }
        .filter(|_| rows == m.rows() && rows.is_multiple_of(32));
        let (mut data, offset) = match mapped {
            Some((buffer, offset)) => {
                ensure!(
                    rows < m.rows() && offset + m.bytes().len() <= buffer.length(),
                    "invalid mapped expert range"
                );
                self.mapped_expert_bytes
                    .set(self.mapped_expert_bytes.get() + m.bytes().len());
                (buffer, offset)
            }
            None => (self.metal.upload(m.bytes())?, 0),
        };
        if let Some(pack_kernel) = pack {
            let packed = self.metal.allocate(data.length())?;
            self.execute(1, |p| {
                p.grid(
                    pack_kernel,
                    (rows / 32, m.cols() / 256),
                    4,
                    &[&data, &packed],
                    &[stride],
                )
            })?;
            data = packed;
        }
        Ok(Linear {
            data,
            offset,
            cols: u32::try_from(m.cols())?,
            rows: u32::try_from(rows)?,
            stride,
            kind: m.kind(),
            packed_head: pack.is_some(),
            planes: None,
        })
    }
    pub fn values(&self, m: Matrix<'_>, key: &str) -> Result<Buffer> {
        let mut values = vec![0.; m.rows() * m.cols()];
        for (i, row) in values.chunks_exact_mut(m.cols()).enumerate() {
            bq_ops::decode_row(m, i, row)?;
        }
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "nonfinite parameter {key}"
        );
        self.metal.upload(&values)
    }
    pub fn track_draft_weight(&self, data: &Buffer) {
        if let Some(set) = &self.draft_weights {
            set.addAllocation(ProtocolObject::from_ref(&**data));
        }
    }
    pub fn begin_draft_weights(&mut self) {
        debug_assert!(self.qwen_tiles());
        // The device is already gated on Metal 4. Residency is an
        // optimization: normal implicit buffer residency remains valid.
        self.draft_weights = self
            .metal
            .device
            .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
            .ok();
    }
    pub fn commit_draft_weights(&self) {
        if let Some(set) = &self.draft_weights {
            set.commit();
        }
    }
    pub fn allocated(&self) -> usize {
        self.metal.device.currentAllocatedSize()
    }
    pub fn floats(&self, n: usize) -> Result<Buffer> {
        self.metal
            .allocate(n.checked_mul(4).context("allocation overflow")?)
    }
    pub fn execute(&self, n: usize, f: impl FnOnce(&Pass<'_>)) -> Result<()> {
        self.execute_paths(n, &super::tree::Paths::default(), super::Phase::Decode, f)
    }
    pub fn execute_paths(
        &self,
        n: usize,
        paths: &super::tree::Paths,
        phase: super::Phase,
        f: impl FnOnce(&Pass<'_>),
    ) -> Result<()> {
        autoreleasepool(|_| {
            let cmd = self
                .metal
                .queue
                .commandBuffer()
                .context("creating model command")?;
            // A long prompt can leave most draft weights unused for
            // minutes. Declare them for this prefill command only.
            // Metal releases the request with the command buffer.
            if phase == super::Phase::Prefill {
                if let Some(set) = &self.draft_weights {
                    cmd.useResidencySet(set);
                }
            }
            let encoder = cmd
                .computeCommandEncoder()
                .context("creating model encoder")?;
            // SAFETY: immutable IQ tables and copied paths occupy slots 13 and 14 for the pass.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&*self.metal.iq_grids), 0, 13);
                encoder.setBytes_length_atIndex(
                    NonNull::from(&paths.0).cast(),
                    size_of_val(&paths.0),
                    14,
                );
            }
            f(&Pass {
                gpu: self,
                encoder: &encoder,
                paths,
                n,
                last_prompt: false,
                phase,
            });
            encoder.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            ensure!(
                cmd.status() == MTLCommandBufferStatus::Completed,
                "model dispatch failed: {:?}",
                cmd.error()
            );
            Ok(())
        })
    }
}

// These copy functions are only used between synchronous execute calls. Never
// return a slice whose lifetime could overlap a subsequent GPU command.
pub(super) fn put(buf: &Buffer, start: usize, values: &[f32]) {
    assert!(start + values.len() <= buf.length() / 4);
    // SAFETY: shared, aligned storage, checked range and a nonaliasing CPU slice.
    unsafe {
        ptr::copy_nonoverlapping(
            values.as_ptr(),
            buf.contents().as_ptr().cast::<f32>().add(start),
            values.len(),
        );
    }
}
pub(super) fn get(buf: &Buffer, start: usize, values: &mut [f32]) {
    assert!(start + values.len() <= buf.length() / 4);
    // SAFETY: the last writer has completed, the destination is a disjoint slice.
    unsafe {
        ptr::copy_nonoverlapping(
            buf.contents().as_ptr().cast::<f32>().add(start),
            values.as_mut_ptr(),
            values.len(),
        );
    }
}

pub(super) fn slide(buffer: &Buffer, src: usize, dst: usize, stride: usize) {
    assert!(src.max(dst) < buffer.length() / stride);
    let base = buffer.contents().as_ptr().cast::<u8>();
    // SAFETY: idle shared buffer, both whole rows are in bounds. Overlap is allowed.
    unsafe {
        ptr::copy(base.add(src * stride), base.add(dst * stride), stride);
    }
}

pub(super) fn copy(src: &Buffer, dst: &Buffer, bytes: usize) {
    assert!(bytes <= src.length() && bytes <= dst.length());
    // SAFETY: both buffers are idle; ptr::copy also permits aliasing.
    unsafe {
        ptr::copy(
            src.contents().as_ptr().cast::<u8>(),
            dst.contents().as_ptr().cast(),
            bytes,
        );
    }
}

pub(super) struct Region<'a> {
    pub buffer: &'a Buffer,
    pub offset: usize,
    pub len: usize,
}
impl Region<'_> {
    fn addr(&self) -> *mut u8 {
        assert!(self
            .offset
            .checked_add(self.len)
            .is_some_and(|n| n <= self.buffer.length()));
        // SAFETY: offset is measured in bytes and bounded by the allocation.
        unsafe {
            self.buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(self.offset)
        }
    }
    pub fn append(&self, data: &mut Vec<u8>) {
        // SAFETY: the GPU is idle, all bytes of this live region have been
        // initialized, and the view cannot outlive this immediate copy.
        data.extend_from_slice(unsafe { std::slice::from_raw_parts(self.addr(), self.len) });
    }
    pub fn import(&self, data: &[u8]) {
        assert_eq!(self.len, data.len());
        // SAFETY: GPU is idle and the checkpoint is not a Metal buffer.
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), self.addr(), self.len);
        }
    }
}

pub(super) struct Linear {
    data: Buffer,
    offset: usize,
    cols: u32,
    rows: u32,
    stride: u32,
    pub(super) kind: Kind,
    pub(super) packed_head: bool,
    planes: Option<gguf_tiles::Planes>,
}
pub(super) struct Load<'a> {
    pub gpu: &'a Gpu,
    pub model: &'a Weights,
    pub prefix: String,
}
impl Load<'_> {
    fn tensor(&self, key: &str, shape: &[usize]) -> Result<Matrix<'_>> {
        self.model.tensor(&format!("{}{key}", self.prefix), shape)
    }
    pub fn linear(&self, key: &str, cols: usize, rows: usize) -> Result<Linear> {
        self.project(key, cols, rows, None)
    }
    pub fn expert(&self, key: &str, cols: usize, rows: usize) -> Result<Linear> {
        self.project(key, cols, rows, Some(256))
    }
    pub(super) fn project(
        &self,
        key: &str,
        cols: usize,
        rows: usize,
        expert: Option<usize>,
    ) -> Result<Linear> {
        let mut shape = vec![cols, rows];
        if let Some(count) = expert {
            shape.push(count);
        }
        if key == "ffn_gate_inp_shexp.weight" {
            shape.truncate(1);
        }
        let name = format!("{}{key}", self.prefix);
        let matrix = self.model.tensor(&name, &shape)?;
        let mapped = if expert.is_some() {
            self.gpu.map_expert(self.model, &name)?
        } else {
            None
        };
        self.gpu.project_weights(matrix, rows, mapped)
    }
    pub fn norm(&self, key: &str, n: usize) -> Result<Buffer> {
        self.values(key, &[n])
    }
    pub fn values(&self, key: &str, dims: &[usize]) -> Result<Buffer> {
        self.gpu.values(self.tensor(key, dims)?, key)
    }
}

pub(super) struct Pass<'a> {
    gpu: &'a Gpu,
    encoder: &'a ProtocolObject<dyn MTLComputeCommandEncoder>,
    paths: &'a super::tree::Paths,
    pub n: usize,
    last_prompt: bool,
    phase: super::Phase,
}
impl Pass<'_> {
    /// Same encoder and straight paths, restricted to materialized row 0.
    pub fn last_prompt_row(&self) -> Self {
        debug_assert!(self.uses_qwen_tiles() && !self.decoding() && self.paths.0[0] == 0);
        Self {
            n: 1,
            last_prompt: true,
            ..*self
        }
    }
    pub fn final_prompt(&self) -> bool {
        self.last_prompt
    }
    pub fn decoding(&self) -> bool {
        self.phase == super::Phase::Decode
    }

    pub fn commit_taps(&self, x: &Buffer, history: &Buffer, pos: u32, live: usize, stride: u32) {
        if self.n + 9 > super::CONV_RING {
            self.dispatch(
                "commit_taps",
                256,
                live,
                &[x, history],
                &[pos, (self.n - live) as u32, stride],
            );
        }
    }
    pub fn dispatch(
        &self,
        name: &str,
        width: usize,
        height: usize,
        bufs: &[&Buffer],
        params: &[u32],
    ) {
        self.grid(name, (width, height), 1, bufs, params);
    }
    pub(super) fn bind(&self, name: &str, bufs: &[&Buffer], params: &[u32]) {
        let e = self.encoder;
        // SAFETY: all model shapes were validated by Load. setBytes copies
        // its parameters immediately. Bound buffers live through submission.
        unsafe {
            e.setComputePipelineState(&self.gpu.kernels[name]);
            for (i, &buf) in bufs.iter().enumerate() {
                e.setBuffer_offset_atIndex(Some(&**buf), 0, i);
            }
            if let Some(first) = params.first() {
                e.setBytes_length_atIndex(NonNull::from(first).cast(), size_of_val(params), 15);
            }
        }
    }
    pub(super) fn grid(
        &self,
        name: &str,
        (width, height): (usize, usize),
        simds: usize,
        bufs: &[&Buffer],
        params: &[u32],
    ) {
        self.bind(name, bufs, params);
        self.launch(width, height, simds);
    }
    fn launch(&self, width: usize, height: usize, simds: usize) {
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width,
                height,
                depth: 1,
            },
            MTLSize {
                width: 32 * simds,
                height: 1,
                depth: 1,
            },
        );
    }
    pub fn run(&self, name: &str, width: usize, bufs: &[&Buffer], p: &[u32]) {
        self.dispatch(name, width, self.n, bufs, p);
    }
    pub fn mul(&self, w: &Linear, x: &Buffer, y: &Buffer) {
        self.rows(w, x, y, 0, self.n);
    }
    pub fn rows(&self, w: &Linear, x: &Buffer, y: &Buffer, start: usize, n: usize) {
        assert!(
            (start + n) * w.cols as usize <= x.length() / self.gpu.activations.bytes()
                && n * w.rows as usize <= y.length() / 4
        );
        if let Some(layout) = w.planes {
            return self.packed_projection(w, layout, x, y, start, n);
        }
        if self.gpu.tiles.is_some()
            && matches!(
                (w.cols, w.rows),
                (2304, 24 | 32 | 128) | (2048, 128 | 256 | 512)
            )
            && matches!(w.kind, Kind::F32 | Kind::BF16)
        {
            let kernel = if w.kind == Kind::BF16 {
                "ink_float_bf16"
            } else {
                "ink_float_f32"
            };
            self.grid(
                kernel,
                (w.rows as usize / 8, n.div_ceil(32)),
                8,
                &[x, &w.data, y],
                &[n as u32, w.cols, w.rows, start as u32],
            );
            return;
        }
        let prefill = self.phase == super::Phase::Prefill;
        let short = (64..=512).contains(&w.rows);
        if !prefill && short && w.cols.is_multiple_of(256) {
            let kernel = match w.kind {
                Kind::Q8_0 => Some("short_mm8"),
                Kind::F32 => Some("short_mm0"),
                Kind::BF16 => Some("short_mm30"),
                _ => None,
            };
            if let Some(kernel) = kernel {
                let padded = (start + n.next_multiple_of(8)) * w.cols as usize
                    <= x.length() / self.gpu.activations.bytes();
                self.grid(
                    kernel,
                    ((w.rows as usize).div_ceil(8), n.div_ceil(8)),
                    8,
                    &[&w.data, x, y],
                    &[
                        w.cols,
                        w.rows,
                        w.stride,
                        w.kind as u32,
                        start as u32,
                        n as u32,
                        padded as u32,
                    ],
                );
                return;
            }
        }
        if self.gpu.inkling && matches!(w.kind, Kind::Q4K | Kind::Q5K | Kind::Iq3Xxs | Kind::Iq4Xs)
        {
            let (kernel, tile) = if w.kind == Kind::Iq4Xs && w.packed_head {
                ("ink_vocab", 8)
            } else if n > 16 {
                ("ink_dense32", 32)
            } else {
                ("ink_dense8", 8)
            };
            assert!(w.cols.is_multiple_of(256));
            self.grid(
                kernel,
                ((w.rows as usize).div_ceil(32), n.div_ceil(tile)),
                4,
                &[&w.data, x, y],
                &[
                    w.cols,
                    w.rows,
                    w.stride,
                    w.kind as u32,
                    start as u32,
                    n as u32,
                ],
            );
            return;
        }
        let matrix = matches!(w.kind, Kind::Q8_0 | Kind::Q6K | Kind::BF16)
            || (prefill && w.kind == Kind::F32 && w.rows >= 64);
        if matrix && w.cols.is_multiple_of(128) {
            let (kernel, tile, rows) = match w.kind {
                Kind::Q8_0
                    if prefill && w.rows >= 512 && n >= 64 && n.div_ceil(32).is_multiple_of(2) =>
                {
                    ("prefill8_wide", 64, 32)
                }
                Kind::Q8_0 if n > 16 && (prefill || w.rows >= 512) => ("prefill8", 32, 32),
                Kind::Q8_0 if prefill || w.rows >= 512 => ("verify8", 8, 32),
                Kind::F32 if n > 16 => ("prefill0", 32, 32),
                Kind::F32 => ("verify0", 8, 32),
                Kind::Q6K if w.packed_head => ("verify_head", 8, 32),
                Kind::Q6K => ("verify14", 8, 32),
                Kind::BF16
                    if self.gpu.inkling
                        && !prefill
                        && n <= 8
                        && w.rows.is_multiple_of(32)
                        && w.rows <= 4096
                        && (start + 8) * w.cols as usize
                            <= x.length() / self.gpu.activations.bytes() =>
                {
                    ("ink_bf8", 8, 32)
                }
                Kind::BF16 if n > 16 => ("prefill30", 32, 32),
                Kind::BF16 => ("verify30", 8, 32),
                _ => match n {
                    1 => ("dense1", 1, 4),
                    2 => ("dense2", 2, 4),
                    3 | 4 => ("dense4", 4, 4),
                    _ => ("dense8", 8, 4),
                },
            };
            self.grid(
                kernel,
                ((w.rows as usize).div_ceil(rows), n.div_ceil(tile)),
                4,
                &[&w.data, x, y],
                &[
                    w.cols,
                    w.rows,
                    w.stride,
                    w.kind as u32,
                    start as u32,
                    n as u32,
                ],
            );
        } else {
            self.dispatch(
                "project",
                w.rows as usize,
                n,
                &[&w.data, x, y, x],
                &[w.cols, w.rows, w.stride, w.kind as u32, 0, 0, start as u32],
            );
        }
    }
    fn expert_group(&self) -> u32 {
        if self.phase == super::Phase::Prefill {
            32
        } else if self.n >= 2 {
            2
        } else {
            1
        }
    }
    pub fn group_experts(&self, b: &super::Work, gate: &Linear, down: &Linear) {
        let tile = self.expert_group();
        if tile == 1 {
            return;
        }
        let channels = if tile == 32 { 32 } else { 16 };
        assert!(
            self.n <= super::BATCH
                && gate.rows.is_multiple_of(channels)
                && down.rows.is_multiple_of(channels)
        );
        self.dispatch(
            "route_init",
            1,
            1,
            &[&b.route_sizes],
            &[gate.rows / channels, down.rows / channels],
        );
        self.dispatch(
            "route_group",
            256,
            1,
            &[&b.experts, &b.route_groups, &b.route_sizes],
            &[self.n as u32 * 8, tile],
        );
    }
    pub fn routed(&self, w: &Linear, x: &Buffer, y: &Buffer, b: &super::Work, down: bool) {
        let tile = self.expert_group();
        let (kernel, channels) = match (w.kind, tile) {
            (Kind::Q4K, 32) => ("expert12", 32),
            (Kind::Q5K, 32) => ("expert13", 32),
            (Kind::Q6K, 32) => ("expert14", 32),
            (Kind::Q4K, _) => ("routed12", 16),
            (Kind::Q5K, _) => ("routed13", 16),
            (Kind::Q6K, _) => ("routed14", 16),
            _ => ("project", 1),
        };
        assert!((w.rows as usize).is_multiple_of(channels));
        let grouped = tile > 1 && channels > 1;
        let params = [
            w.cols,
            w.rows,
            w.stride,
            w.kind as u32,
            8,
            down as u32,
            grouped as u32,
        ];
        let bufs = [&w.data, x, y, &b.experts, &b.route_groups];
        self.bind(kernel, &bufs, &params);
        if w.offset != 0 {
            // SAFETY: slot 0 is bound above. The entire matrix lies within
            // the page span and the offset is aligned for all packed loads.
            unsafe {
                self.encoder.setBufferOffset_atIndex(w.offset, 0);
            }
        }
        if grouped {
            // SAFETY: route_init writes two 16-byte aligned grids for the validated
            // row counts. Each of the 8*n assignments occurs in exactly one group,
            // so the indirect height is bounded by route_groups capacity.
            unsafe {
                self.encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                &b.route_sizes,usize::from(down)*16,MTLSize{width:128,height:1,depth:1});
            }
        } else {
            let simds = if channels == 1 { 1 } else { 4 };
            self.launch(w.rows as usize / channels, self.n * 8, simds);
        }
    }
    // Group independent projections of the same batch. Each segment uses
    // its original format and row stride, including the packed Q6 layout.
    pub(super) fn ink_attention_projections(
        &self,
        weights: [&Linear; 5],
        inputs: [&Buffer; 3],
        b: &super::inkling::Work,
    ) {
        let [q, k, v, gate, sink] = weights;
        let [qx, kx, vx] = inputs;
        // 96 Q, 32 K, 32 V, 96 gate tiles plus the partial sink tile.
        let widths = [3072, 1024, 1024, 3072, 24];
        if self.phase == super::Phase::Decode
            && self.n <= 8
            && weights.iter().all(|w| w.planes.is_none())
            && weights.map(|w| w.rows) == widths
            && weights.iter().all(|w| w.cols == 2304 && w.offset == 0)
            && sink.kind == Kind::BF16
            && weights[..4].iter().all(|w| {
                matches!(w.kind, Kind::Q8_0 | Kind::Q4K | Kind::Q5K | Kind::Iq3Xxs)
                    || w.kind == Kind::Q6K && w.packed_head
            })
        {
            let args = weights.map(|w| [w.cols, w.rows, w.stride, w.kind as u32, 0, self.n as u32]);
            self.grid(
                "ink_qkvg",
                (257, 1),
                4,
                &[
                    &q.data, &k.data, &v.data, &gate.data, qx, kx, vx, &b.q, &b.k, &b.v, &b.gate,
                    &sink.data, &b.sink,
                ],
                args.as_flattened(),
            );
        } else {
            self.mul(q, qx, &b.q);
            self.mul(k, kx, &b.k);
            self.mul(v, vx, &b.v);
            self.mul(gate, qx, &b.gate);
            self.mul(sink, qx, &b.sink);
        }
    }
    // Match prefill reductions even when a checkpoint leaves a short
    // last chunk. Decode keeps the same order at every speculative width.
    pub(super) fn ink_group(&self) -> u32 {
        if self.phase == super::Phase::Prefill {
            32
        } else if self.n > 1 {
            4
        } else {
            1
        }
    }
    pub(super) fn ink_experts(
        &self,
        w: &Linear,
        x: &Buffer,
        y: &Buffer,
        b: &super::inkling::Work,
        down: bool,
    ) {
        let grouped = self.ink_group() > 1;
        let (tile, row) = match w.kind {
            Kind::Iq2Xxs => ("ink_tile16", "ink_row16"),
            Kind::Iq2Xs => ("ink_tile17", "ink_row17"),
            Kind::Iq1S => ("ink_tile19", "ink_row19"),
            Kind::Iq2S => ("ink_tile22", "ink_row22"),
            Kind::NvFp4 => ("ink_tile40", "ink_row40"),
            Kind::Q2_0 => ("ink_tile42", "ink_row42"),
            _ => unreachable!("validated Inkling expert layout"),
        };
        let kernel = if self.ink_group() == 32 { tile } else { row };
        let params = [
            w.cols,
            w.rows,
            w.stride,
            w.kind as u32,
            8,
            down as u32,
            grouped as u32,
        ];
        self.bind(kernel, &[&w.data, x, y, &b.ids, &b.groups], &params);
        if w.offset != 0 {
            // SAFETY: load verified the complete stack lies within the mapped pages.
            unsafe {
                self.encoder.setBufferOffset_atIndex(w.offset, 0);
            }
        }
        if grouped {
            // SAFETY: this stream's route_init/group has just written matching expert grids.
            unsafe {
                self.encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                &b.dispatch,usize::from(down)*16, MTLSize{width:128,height:1,depth:1});
            }
        } else {
            self.launch(w.rows as usize / 16, self.n * 8, 4);
        }
    }
    pub fn index(&self, b: &super::Work, kv: &Buffer, pos: u32, blocks: usize) {
        let (kernel, tile) = if self.n > 8 {
            ("index_scores8", 8)
        } else {
            ("index_scores1", 1)
        };
        assert!(self.n.next_multiple_of(tile) <= self.gpu.qwen_batch());
        // Keep selections for all prompt rows. The much larger score matrix
        // only needs to survive until this chunk's top blocks are selected.
        for first in (0..self.n).step_by(super::state::INDEX_ROWS) {
            let n = (self.n - first).min(super::state::INDEX_ROWS);
            assert!(blocks * n <= b.scratch.length() / 4);
            self.grid(
                kernel,
                (blocks.div_ceil(64), n.div_ceil(tile)),
                4,
                &[&b.value, kv, &b.scratch],
                &[blocks as u32, pos, self.n as u32, first as u32],
            );
            self.select(&b.scratch, &b.selected, pos, blocks, first, n);
        }
    }
    fn select(
        &self,
        scores: &Buffer,
        selected: &Buffer,
        pos: u32,
        blocks: usize,
        first: usize,
        n: usize,
    ) {
        self.grid(
            "index_select",
            (1, n),
            16,
            &[scores, selected],
            &[pos, blocks as u32, first as u32],
        );
    }
    pub fn attend(&self, b: &super::Work, kv: &Buffer, pos: u32, d: u32) {
        let kernel = if d == 128 { "attend128" } else { "attend256" };
        for first in (0..self.n).step_by(super::state::ATTN_ROWS) {
            let n = (self.n - first).min(super::state::ATTN_ROWS);
            let tiles = (pos as usize + first + n).div_ceil(128).min(17);
            let params = [pos, d, tiles as u32, first as u32];
            self.grid(
                kernel,
                (2 * tiles, n),
                4,
                &[&b.query, kv, &b.qkvz, &b.selected, &b.context, &b.scratch],
                &params,
            );
            if tiles > 1 {
                self.dispatch(
                    "merge_heads",
                    16,
                    n,
                    &[&b.scratch, &b.qkvz, &b.context],
                    &params,
                );
            }
        }
    }
    pub fn rank(&self, b: &super::Work, n: usize, k: usize) {
        debug_assert!(k == 1 || k == 16);
        self.rank_data(b.logits(), &b.rank, &b.top, n, k, super::VOCAB);
    }
    pub(super) fn rank_data(
        &self,
        logits: &Buffer,
        rank: &[Buffer; 2],
        top: &Buffer,
        n: usize,
        k: usize,
        vocab: usize,
    ) {
        let mut src = logits;
        let mut count = vocab;
        let mut tmp = 0;
        loop {
            let groups = count.div_ceil(256);
            let dst = if groups == 1 { top } else { &rank[tmp] };
            self.dispatch(
                "rank_logits",
                groups,
                n,
                &[src, dst],
                &[
                    count as u32,
                    k as u32,
                    groups as u32,
                    u32::from(count != vocab),
                ],
            );
            if groups == 1 {
                break;
            }
            count = groups * k;
            tmp ^= 1;
            src = dst;
        }
    }
    pub fn ple_input<'a>(&self, b: &'a super::Work) -> &'a Buffer {
        if self.gpu.activations == super::Activations::Fp32 {
            return &b.ple;
        }
        self.run("pack_ple", 16, &[&b.ple, &b.mixed], &[]);
        &b.mixed
    }
    pub fn float_norm(&self, x: &Buffer, weight: &Buffer, y: &Buffer) {
        self.grid("float_norm", (4, self.n), 16, &[x, weight, y], &[4]);
    }
    pub fn norm(&self, x: &Buffer, weight: &Buffer, y: &Buffer, groups: usize) {
        self.grid(
            "normalize",
            (groups, self.n),
            16,
            &[x, weight, y],
            &[groups as u32],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rank_reduces_whole_vocabulary_and_breaks_ties_by_id() -> Result<()> {
        let g = Gpu::new(super::super::KvFormat::Fp32)?;
        let b = super::super::Work::new(&g, 16)?;
        let vocab = super::super::VOCAB;
        let mut row = vec![-1.; vocab];
        for i in 0..16 {
            row[vocab - 1 - i * 9000] = 9.;
        }
        put(b.logits(), 0, &row);
        row[1234] = f32::NAN;
        put(b.logits(), vocab, &row);
        g.execute(2, |p| p.rank(&b, 2, 16))?;
        let mut result = [0.; 64];
        get(&b.top, 0, &mut result);
        for (i, pair) in result[..32].as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(pair[0].to_bits() as usize, vocab - 1 - (15 - i) * 9000);
            assert_eq!(pair[1], 9.);
        }
        assert_eq!(result[32].to_bits(), u32::MAX);
        g.execute(2, |p| p.rank(&b, 2, 1))?;
        get(&b.top, 0, &mut result[..4]);
        assert_eq!(result[0].to_bits() as usize, vocab - 1 - 15 * 9000);
        assert_eq!(result[2].to_bits(), u32::MAX);
        Ok(())
    }
    #[test]
    fn parallel_top_blocks_matches_stable_order_at_context_limit() -> Result<()> {
        let g = Gpu::new(super::super::KvFormat::Bf16)?;
        let n = 5;
        let blocks = super::super::MAX_CONTEXT / 4;
        let pos = blocks * 4 - n;
        let scores: Vec<_> = (0..blocks * n)
            .map(|i| match i / blocks {
                0 => 0.,
                1 => ((i * 257 + i / 29) % 31) as f32,
                2 => f32::from_bits(1f32.to_bits() + (i % 990) as u32),
                _ => ((i * 1567 + i / 77) % 12347) as f32 / 713.,
            })
            .collect();
        let input = g.metal.upload(&scores)?;
        let output = g.floats(n * 512)?;
        g.execute(n, |p| p.select(&input, &output, pos as u32, blocks, 0, n))?;
        let mut ids = vec![0.; n * 512];
        get(&output, 0, &mut ids);
        for row in 0..n {
            let mut indices: Vec<_> = (0..(pos + row + 1) / 4).collect();
            indices.sort_by(|&a, &b| scores[row * blocks + b].total_cmp(&scores[row * blocks + a]));
            indices.truncate(512);
            indices.sort_unstable();
            assert!(
                ids[row * 512..(row + 1) * 512]
                    .iter()
                    .zip(indices)
                    .all(|(got, i)| got.to_bits() as usize == i),
                "incorrect selection on row {row}"
            );
        }
        Ok(())
    }
    #[test]
    fn text_kernels_and_indexer_ties() -> Result<()> {
        let g = Gpu::new(super::super::KvFormat::Fp32)?;
        let mut scores = vec![0f32; 520];
        scores[519] = 3.0;
        scores[515] = 2.;
        let score = g.metal.upload(&scores)?;
        let indices = g.floats(512)?;
        g.execute(1, |p| p.select(&score, &indices, 2079, 520, 0, 1))?;
        let mut selected = vec![0f32; 512];
        get(&indices, 0, &mut selected);
        let selected: Vec<_> = selected.into_iter().map(f32::to_bits).collect();
        assert_eq!(selected, (0..510).chain([515, 519]).collect::<Vec<_>>());
        Ok(())
    }
}

#[cfg(test)]
mod mapped_tests {
    use super::*;
    use crate::text::{KvFormat, Work};
    use std::io::Write;

    #[test]
    fn mapped_expert_uses_its_offset_after_the_loader_drops() -> Result<()> {
        let path = std::env::temp_dir().join(format!("bq-metal-map-{}.gguf", std::process::id()));
        let mut file = std::fs::File::create_new(&path)?;
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        for x in [1u64, 0, 1] {
            bytes.extend(x.to_le_bytes());
        }
        bytes.push(b'w');
        bytes.extend(3u32.to_le_bytes());
        for x in [256u64, 32, 256] {
            bytes.extend(x.to_le_bytes());
        }
        bytes.extend(12u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(96, 0);
        for i in 0..32 * 256 {
            let mut block = [0u8; 144];
            block[1] = 0x3c; // scale one
            block[4] = 1;
            block[16] = (i / 32 % 15 + 1) as u8;
            bytes.extend(block);
        }
        bytes.resize(bytes.len() + 65536, 0);
        file.write_all(&bytes)?;
        drop(file);

        let mut g = Gpu::new(KvFormat::Bf16)?;
        let model = Weights::open(&path)?;
        g.metal.allocation_limit = Some(g.allocated() + 4096);
        assert!(g.map_expert(&model, "w").is_err());
        g.metal.allocation_limit = None;
        let linear = Load {
            gpu: &g,
            model: &model,
            prefix: String::new(),
        }
        .expert("w", 256, 32)?;
        assert_eq!(linear.offset, 96);
        assert_eq!(g.mapped_expert_bytes.get(), 144 * 32 * 256);
        let expected = model.tensor("w", &[256, 32, 256])?.bytes().as_ptr();
        assert_eq!(
            linear
                .data
                .contents()
                .as_ptr()
                .cast::<u8>()
                .wrapping_add(linear.offset),
            expected.cast_mut()
        );
        drop(model);

        let b = Work::new(&g, 16)?;
        let x = g.metal.upload(&[1f32; 8 * 256])?;
        let y = g.floats(8 * 8 * 32)?;
        let route = (0..64)
            .map(|i| f32::from_bits((i * 31) % 256))
            .collect::<Vec<_>>();
        put(&b.experts, 0, &route);
        for (n, phase) in [
            (1, super::super::Phase::Decode),
            (8, super::super::Phase::Decode),
            (8, super::super::Phase::Prefill),
        ] {
            g.execute_paths(n, &Default::default(), phase, |p| {
                p.group_experts(&b, &linear, &linear);
                p.routed(&linear, &x, &y, &b, false);
            })?;
            let mut out = vec![0.; 8 * n * 32];
            get(&y, 0, &mut out);
            for (id, row) in route.iter().zip(out.as_chunks::<32>().0) {
                assert_eq!(row, &[(id.to_bits() % 15 + 1) as f32; 32]);
            }
        }
        drop(linear);
        std::fs::remove_file(path)?;
        Ok(())
    }
}
