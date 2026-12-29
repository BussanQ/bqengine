//! Metal backend for one resident Q4_K matrix-vector product.
#![cfg(target_os = "macos")]

pub mod text;

use std::mem::{size_of, size_of_val, MaybeUninit};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{anyhow, ensure, Context, Result};
use bq_tensor::Q4KMatrix;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLibrary, MTLResourceOptions, MTLSize,
};

const SOURCE: &str = concat!(
    include_str!("../../../kernels/quant/q4_k_gemv.metal"),
    "\n",
    include_str!("../../../kernels/quant/iq.metal"),
    "\n",
    include_str!("../../../kernels/quant/project.metal")
);
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

pub struct Metal {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Pipeline,
    project: Pipeline,
    iq_grids: Buffer,
    allocation_limit: Option<usize>,
    peak_allocated: AtomicUsize,
}

fn compile(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    name: &str,
) -> Result<Pipeline> {
    let function = library
        .newFunctionWithName(&NSString::from_str(name))
        .with_context(|| format!("missing Metal kernel {name}"))?;
    let pipeline = device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| anyhow!("building {name}: {e:?}"))?;
    ensure!(
        pipeline.threadExecutionWidth() == 32,
        "{name}: expected 32 SIMD lanes"
    );
    Ok(pipeline)
}

impl Metal {
    pub fn new() -> Result<Self> {
        Self::for_projections(text::Activations::Fp32)
    }

    fn for_projections(activations: text::Activations) -> Result<Self> {
        let source = activations.source(SOURCE);
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().context("no Metal device")?;
            let queue = device
                .newCommandQueue()
                .context("creating Metal command queue")?;
            let library = device
                .newLibraryWithSource_options_error(&NSString::from_str(&source), None)
                .map_err(|e| anyhow!("compiling Metal projections: {e:?}"))?;
            let pipeline = compile(&device, &library, "q4_k_gemv")?;
            let project = compile(&device, &library, "project")?;
            let tables = bq_ops::IQ_GRIDS;
            // SAFETY: Metal copies the entire static, non-empty byte array.
            let iq_grids = unsafe {
                device.newBufferWithBytes_length_options(
                    ptr::NonNull::from(&tables[0]).cast(),
                    tables.len(),
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .context("uploading IQ lookup tables")?;
            Ok(Self {
                device,
                queue,
                pipeline,
                project,
                iq_grids,
                allocation_limit: None,
                peak_allocated: AtomicUsize::new(0),
            })
        })
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    pub fn unified_memory(&self) -> bool {
        self.device.hasUnifiedMemory()
    }

    pub fn recommended_working_set(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    pub fn simd_width(&self) -> usize {
        self.pipeline.threadExecutionWidth()
    }

    fn check_allocation(&self, len: usize) -> Result<()> {
        ensure!(
            len <= self.device.maxBufferLength(),
            "buffer too large for Metal: {len} bytes"
        );
        if let Some(limit) = self.allocation_limit {
            let used = self.device.currentAllocatedSize();
            ensure!(
                len <= limit.saturating_sub(used),
                "Metal budget exceeded: {used} bytes in use, requested {len}, limit {limit}"
            );
        }
        Ok(())
    }

    fn allocate(&self, len: usize) -> Result<Buffer> {
        self.check_allocation(len)?;
        let buffer = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .with_context(|| format!("allocating {len} bytes of shared Metal memory"))?;
        self.track_allocation(buffer)
    }

    fn track_allocation(&self, buffer: Buffer) -> Result<Buffer> {
        let used = self.device.currentAllocatedSize();
        self.peak_allocated.fetch_max(used, Ordering::Relaxed);
        if let Some(limit) = self.allocation_limit {
            ensure!(
                used <= limit,
                "Metal budget exceeded after allocation alignment"
            );
        }
        Ok(buffer)
    }

    fn peak_bytes(&self) -> usize {
        let current = self.device.currentAllocatedSize();
        current.max(self.peak_allocated.fetch_max(current, Ordering::Relaxed))
    }

    fn upload<T: Copy + Send + Sync>(&self, data: &[T]) -> Result<Buffer> {
        let len = size_of_val(data);
        let buffer = self.allocate(len)?;
        // SAFETY: this fresh shared allocation is disjoint, aligned for the
        // numeric input and private to this call until all writers have joined.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                buffer.contents().as_ptr().cast::<MaybeUninit<T>>(),
                data.len(),
            )
        };
        // Parallelize page faults on large mmap-backed expert stacks. Avoid
        // making an intermediate copy of an entire expert or model shard.
        if len >= 16 << 20 {
            let span = data.len().div_ceil(8);
            std::thread::scope(|scope| -> Result<()> {
                for (src, out) in data.chunks(span).zip(dst.chunks_mut(span)) {
                    std::thread::Builder::new().spawn_scoped(scope, move || {
                        out.write_copy_of_slice(src);
                    })?;
                }
                Ok(())
            })?;
        } else {
            dst.write_copy_of_slice(data);
        }
        Ok(buffer)
    }

    /// Copy only the selected matrix/expert and input. All buffers are reused across dispatches.
    pub fn prepare(&self, w: Q4KMatrix<'_>, input: &[f32]) -> Result<Gemv<'_>> {
        ensure!(input.len() == w.cols(), "GEMV input length mismatch");
        ensure!(w.rows() <= u32::MAX as usize, "too many Metal threadgroups");
        let blocks = u32::try_from(w.blocks_per_row()).context("Q4_K row too wide for Metal")?;
        let buffers = [
            self.upload(w.bytes())?,
            self.upload(input)?,
            self.allocate(w.rows() * size_of::<f32>())?,
            self.upload(&[blocks])?,
        ];
        Ok(Gemv {
            metal: self,
            buffers,
            rows: w.rows(),
            packed: true,
        })
    }

    pub fn prepare_matrix(&self, w: bq_tensor::Matrix<'_>, input: &[f32]) -> Result<Gemv<'_>> {
        if w.kind() == bq_tensor::Kind::Q4K {
            return self.prepare(Q4KMatrix::new(w.bytes(), w.rows(), w.cols())?, input);
        }
        ensure!(input.len() == w.cols(), "GEMV input length mismatch");
        let params = [
            u32::try_from(w.cols())?,
            u32::try_from(w.rows())?,
            u32::try_from(w.kind().stride(w.cols())?)?,
            w.kind() as u32,
            0,
            0,
            0,
        ];
        let buffers = [
            self.upload(w.bytes())?,
            self.upload(input)?,
            self.allocate(w.rows() * size_of::<f32>())?,
            self.upload(&params)?,
        ];
        Ok(Gemv {
            metal: self,
            buffers,
            rows: w.rows(),
            packed: false,
        })
    }
}

pub struct Gemv<'a> {
    metal: &'a Metal,
    buffers: [Buffer; 4],
    rows: usize,
    packed: bool,
}

impl Gemv<'_> {
    pub fn run(&mut self, output: &mut [f32]) -> Result<()> {
        ensure!(output.len() == self.rows, "GEMV output length mismatch");
        autoreleasepool(|_| {
            let command = self
                .metal
                .queue
                .commandBuffer()
                .context("creating command buffer")?;
            let encoder = command
                .computeCommandEncoder()
                .context("creating compute encoder")?;
            let grid = MTLSize {
                width: self.rows,
                height: 1,
                depth: 1,
            };
            let group = MTLSize {
                width: self.metal.simd_width(),
                height: 1,
                depth: 1,
            };
            // SAFETY: the buffers match the kernel's slots, sizes and element types.
            // There is exactly one SIMD group per row; all buffers live through completion.
            unsafe {
                if self.packed {
                    encoder.setComputePipelineState(&self.metal.pipeline);
                } else {
                    encoder.setComputePipelineState(&self.metal.project);
                    encoder.setBuffer_offset_atIndex(Some(&*self.metal.iq_grids), 0, 13);
                    encoder.setBuffer_offset_atIndex(Some(&*self.buffers[3]), 0, 15);
                }
                for (slot, buffer) in self.buffers.iter().enumerate() {
                    encoder.setBuffer_offset_atIndex(Some(&**buffer), 0, slot);
                }
                encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, group);
                encoder.endEncoding();
            }
            command.commit();
            command.waitUntilCompleted();
            ensure!(
                command.status() == MTLCommandBufferStatus::Completed,
                "Metal dispatch failed: {:?}",
                command.error()
            );
            // SAFETY: completion makes all rows visible to the CPU. Exclusive
            // access to this dispatch prevents another run racing the readback.
            unsafe {
                let src = self.buffers[2].contents().as_ptr().cast::<f32>();
                ptr::copy_nonoverlapping(src, output.as_mut_ptr(), self.rows);
            }
            Ok(())
        })
    }
}
