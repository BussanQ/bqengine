//! A single-owner Metal command queue. Buffers remain live through command
//! completion, including resources reached indirectly via GPU address tables.
mod buffer;
mod device;
mod library;
use buffer::Memory;
pub(crate) use buffer::{Buf, Residency};
pub(crate) use device::Pressure;
use library::Libraries;

use anyhow::{ensure, Context, Result};
use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLGPUFamily,
};
use std::{cell::RefCell, collections::HashMap, rc::Rc};

type Object<T> = Retained<ProtocolObject<T>>;
type Device = Object<dyn MTLDevice>;
type Pipeline = Object<dyn MTLComputePipelineState>;
type Functions = std::collections::BTreeSet<(String, Vec<u32>)>;
type Cache = HashMap<String, HashMap<Vec<u32>, Pipeline>>;

pub(crate) struct Gpu {
    device: Device,
    queue: Object<dyn MTLCommandQueue>,
    libraries: Libraries,
    pipelines: RefCell<Cache>,
    pub(crate) memory: Rc<Memory>,
    pub(crate) limit: usize,
    pub(crate) formats: Option<crate::weights::ProjectionFormats>,
    pub(crate) apple10: bool,
    pub(crate) apple11: bool,
    pub(crate) cores: usize,
}

pub(crate) struct Compute<'a> {
    gpu: &'a Gpu,
    encoder: Object<dyn MTLComputeCommandEncoder>,
    command: Object<dyn MTLCommandBuffer>,
    overlap: bool,
    prefix: Option<Box<Ticket>>,
    resources: Option<RefCell<[Vec<Buf>; 2]>>,

    preparing: Option<Functions>,
    pipelines: std::cell::RefMut<'a, Cache>,
}

impl Gpu {
    #[cfg(test)]
    pub(crate) fn new(limit: u64) -> Result<Self> {
        Self::for_model(limit, None)
    }
    #[cfg(test)]
    pub(crate) fn for_model(
        limit: u64,
        shape: Option<(crate::descriptor::Layout, bool)>,
    ) -> Result<Self> {
        Self::configured(limit, shape, None)
    }

    pub(crate) fn configured(
        limit: u64,
        shape: Option<(crate::descriptor::Layout, bool)>,
        formats: Option<crate::weights::ProjectionFormats>,
    ) -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("no Metal device")?;
        ensure!(
            objc2::available!(macos = 26.4)
                && device.hasUnifiedMemory()
                && device.supportsFamily(MTLGPUFamily::Apple9)
                && device.supportsFamily(MTLGPUFamily::Metal4)
                && device.maxThreadsPerThreadgroup().width >= 1024
                && device.maxThreadgroupMemoryLength() >= 32 << 10,
            "requires macOS 26.4 and Apple GPU family 9 or newer with unified memory"
        );
        let recommendation = device.recommendedMaxWorkingSetSize() as u64;
        let budget = device::working_set(recommendation, limit) as usize;
        ensure!(budget != 0, "device has no reported working set");
        let apple10 = device.supportsFamily(MTLGPUFamily::Apple10);
        let apple11 = apple10 && device.supportsFamily(MTLGPUFamily(1011));
        let cores = device::cores(device.registryID()).unwrap_or(16);
        let queue = device.newCommandQueue().context("creating Metal queue")?;
        let libraries = Libraries::load(&device, shape, apple10, formats.as_ref())?;
        Ok(Self {
            device,
            queue,
            libraries,
            apple10,
            apple11,
            cores,
            pipelines: Default::default(),
            formats,
            limit: budget,
            memory: Rc::new(Memory::new(budget)),
        })
    }

    /// Command queues, compiled pipelines and allocator bookkeeping do
    /// not show up in our count of live MTLBuffers. Keep the same 256 MiB
    /// pipeline and 512 MiB runtime reserves as the engine's memory plan.
    pub fn reserve_runtime(&mut self) -> Result<()> {
        let memory = Rc::get_mut(&mut self.memory).context("memory plan already in use")?;
        let limit = memory.budget;
        memory.budget = limit
            .checked_sub(768 << 20)
            .context("memory budget below runtime overhead")?;
        Ok(())
    }
    pub fn name(&self) -> String {
        self.device.name().to_string()
    }
    pub fn pressure(&self) -> Pressure {
        device::pressure()
    }
    pub fn max_buffer(&self) -> usize {
        self.device.maxBufferLength()
    }
    pub(crate) fn run(&self, encode: impl FnOnce(&mut Compute<'_>) -> Result<()>) -> Result<()> {
        let cmd = self.encode(encode)?;
        cmd.0.commit();
        Ticket(cmd.0, cmd.1).finish()
    }
}

use bytemuck::Pod;
use objc2_foundation::NSRange;
use objc2_metal::{MTLResourceUsage, MTLSize};
use std::ptr::{self, NonNull};

pub(crate) struct Grid(MTLSize);
impl From<usize> for Grid {
    fn from(x: usize) -> Self {
        (x, 1, 1).into()
    }
}
impl From<(usize, usize)> for Grid {
    fn from((x, y): (usize, usize)) -> Self {
        (x, y, 1).into()
    }
}
impl From<(usize, usize, usize)> for Grid {
    fn from((width, height, depth): (usize, usize, usize)) -> Self {
        Self(MTLSize {
            width,
            height,
            depth,
        })
    }
}

/// Extra bindings occur after the parameters. GPU address tables are
/// buffers, so large batches need not fit all their entries into setBytes.
pub(crate) struct Kernel<'a> {
    name: &'a str,
    constants: &'a [u32],
    indirect: Option<(&'a Buf, usize)>,
    extra: &'a [&'a Buf],
    inline: &'a [u8],
}

impl<'a> From<&'a str> for Kernel<'a> {
    fn from(name: &'a str) -> Self {
        Self {
            name,
            constants: &[],
            indirect: None,
            extra: &[],
            inline: &[],
        }
    }
}
impl<'a> Kernel<'a> {
    pub(crate) fn constants(mut self, values: &'a [u32]) -> Self {
        self.constants = values;
        self
    }
    pub(crate) fn indirect(mut self, buf: &'a Buf, offset: usize) -> Self {
        self.indirect = Some((buf, offset));
        self
    }
    pub(crate) fn inline<T: Pod>(mut self, value: &'a T) -> Self {
        self.inline = bytemuck::bytes_of(value);
        self
    }
    pub(crate) fn extra(mut self, values: &'a [&'a Buf]) -> Self {
        self.extra = values;
        self
    }
}

impl Compute<'_> {
    pub fn enable_streaming(&mut self) {
        self.resources = Some(RefCell::default());
    }
    pub fn streaming(&self) -> bool {
        self.resources.is_some()
    }

    /// A route decision or sparse index may be the input to a host
    /// read. Retire the producing command before touching its buffers,
    /// then re-declare every resource reached through lane tables.
    pub fn boundary(&mut self) -> Result<()> {
        self.resources
            .as_ref()
            .context("unplanned host read in a GPU command")?;
        self.cut()?.finish()?;
        let live = self.resources.as_ref().unwrap();
        for (usage, buffers) in live.borrow().iter().enumerate() {
            self.declare(buffers.iter(), usage == 1);
        }
        Ok(())
    }
    fn cut(&mut self) -> Result<Ticket> {
        let next = self
            .gpu
            .queue
            .commandBuffer()
            .context("creating continuation command")?;
        let encoder = next
            .computeCommandEncoder()
            .context("creating continuation encoder")?;
        self.encoder.endEncoding();
        self.encoder = encoder;
        let current = std::mem::replace(&mut self.command, next);
        current.commit();
        Ok(Ticket(current, None))
    }
    pub fn overlap_host_read(&mut self) {
        self.overlap = true;
    }
    /// The suffix can be encoded now, but its host-produced inputs
    /// must be staged before submission.
    pub fn start_prefix(&mut self) -> Result<bool> {
        if !self.overlap {
            return Ok(false);
        }
        self.overlap = false;
        self.submit_prefix()?;
        Ok(true)
    }
    /// Start the independent portion of a graph on the same serial
    /// queue. Keep both completion statuses, even if the suffix fails.
    pub fn submit_prefix(&mut self) -> Result<()> {
        ensure!(
            self.prefix.is_none() && !self.streaming(),
            "nested GPU prefix"
        );
        self.prefix = Some(Box::new(self.cut()?));
        Ok(())
    }
    pub fn persistent<'b>(&self, buffers: impl Iterator<Item = &'b Buf>, write: bool) {
        if let Some(live) = &self.resources {
            let mut groups = live.borrow_mut();
            let group = &mut groups[usize::from(write)];
            let start = group.len();
            group.extend(buffers.cloned());
            self.declare(group[start..].iter(), write);
        } else {
            self.declare(buffers, write);
        }
    }

    fn declare<'b>(&self, buffers: impl Iterator<Item = &'b Buf>, write: bool) {
        let mut usage = MTLResourceUsage::Read;
        if write {
            usage |= MTLResourceUsage::Write;
        }
        let mut objects = buffers
            .map(|b| {
                let object: &ProtocolObject<dyn objc2_metal::MTLResource> =
                    ProtocolObject::from_ref(b.object());
                NonNull::from(object)
            })
            .collect::<Vec<_>>();
        if !objects.is_empty() {
            // SAFETY: shared buffers are retained by their owners through
            // submission. The encoder copies these resource references now.
            unsafe {
                self.encoder.useResources_count_usage(
                    NonNull::from(&mut objects[0]),
                    objects.len(),
                    usage,
                );
            }
        }
    }
    /// Declare every allocation reached through an address table to Metal.
    /// Direct bindings are declared automatically by setBuffers.
    pub(crate) fn use_buffer(&self, buffer: &Buf, write: bool) {
        let mut usage = MTLResourceUsage::Read;
        if write {
            usage |= MTLResourceUsage::Write;
        }
        self.encoder
            .useResource_usage(ProtocolObject::from_ref(buffer.object()), usage);
    }

    #[inline]
    fn bind(&self, first: usize, views: &[&Buf]) {
        if views.is_empty() {
            return;
        }
        let mut pointers = [ptr::null(); 31];
        let mut offsets = [0; 31];
        for (i, view) in views.iter().enumerate() {
            pointers[i] = ptr::from_ref(view.object());
            offsets[i] = view.offset;
        }
        // SAFETY: both initialized spans have views.len() elements. Metal
        // retains each MTLBuffer and copies the offsets during encoding.
        unsafe {
            self.encoder.setBuffers_offsets_withRange(
                NonNull::from(&mut pointers[0]),
                NonNull::from(&mut offsets[0]),
                NSRange::new(first, views.len()),
            )
        }
    }

    #[inline]
    pub(crate) fn call<'a, P: Pod>(
        &mut self,
        kernel: impl Into<Kernel<'a>>,
        groups: impl Into<Grid>,
        threads: impl Into<Grid>,
        buffers: &[&Buf],
        parameters: &P,
    ) -> Result<()> {
        self.dispatch(
            kernel.into(),
            groups.into(),
            threads.into(),
            buffers,
            bytemuck::bytes_of(parameters),
        )
    }

    fn dispatch(
        &mut self,
        kernel: Kernel<'_>,
        Grid(groups): Grid,
        Grid(threads): Grid,
        buffers: &[&Buf],
        params: &[u8],
    ) -> Result<()> {
        let Kernel {
            name,
            constants,
            indirect,
            extra,
            inline,
        } = kernel;
        let pipeline = match self.pipelines.get(name).and_then(|ps| ps.get(constants)) {
            Some(pipeline) => pipeline,
            None => {
                if let Some(functions) = &mut self.preparing {
                    functions.insert((name.to_owned(), constants.to_vec()));
                    return Ok(());
                }
                let pipeline = self
                    .gpu
                    .libraries
                    .specialize(&self.gpu.device, name, constants)?;
                self.pipelines
                    .entry(name.into())
                    .or_default()
                    .entry(constants.into())
                    .or_insert(pipeline)
            }
        };
        let next =
            buffers.len() + usize::from(!params.is_empty()) + usize::from(!inline.is_empty());
        ensure!(
            next + extra.len() <= 31
                && params.len() <= 4096
                && inline.len() <= 4096
                && groups.width != 0
                && groups.height != 0
                && groups.depth != 0
                && threads.width != 0
                && threads.height != 0
                && threads.depth != 0
                && threads.width * threads.height * threads.depth
                    <= pipeline.maxTotalThreadsPerThreadgroup(),
            "invalid dispatch for {name}, grid {groups:?}, threads {threads:?}"
        );
        self.encoder.setComputePipelineState(pipeline);
        self.bind(0, buffers);
        if let Some(first) = params.first() {
            // SAFETY: setBytes copies params.len() initialized Pod bytes.
            unsafe {
                self.encoder.setBytes_length_atIndex(
                    NonNull::from(first).cast(),
                    params.len(),
                    buffers.len(),
                )
            };
        }
        if let Some(first) = inline.first() {
            // SAFETY: the encoder copies the second POD argument, exactly as above.
            unsafe {
                self.encoder.setBytes_length_atIndex(
                    NonNull::from(first).cast(),
                    inline.len(),
                    next - 1,
                );
            }
        }
        self.bind(next, extra);

        if let Some((buf, offset)) = indirect {
            ensure!(
                offset.is_multiple_of(4) && offset <= buf.len.saturating_sub(12) && buf.len >= 12,
                "invalid indirect grid for {name}"
            );
            // SAFETY: the indirect grid is three aligned u32s in a live buffer.
            unsafe {
                self.encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    buf.object(),buf.offset+offset,threads)
            }
        } else {
            self.encoder
                .dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
        }
        Ok(())
    }
}

/// A command in flight holds the worker's arenas exclusively until completion.
/// The completion block only unparks the owner. Buffer access stays on its
/// thread, including when the scheduler retires a cancelled request.
pub(crate) struct Ticket(Object<dyn MTLCommandBuffer>, Option<Box<Ticket>>);
impl Ticket {
    pub fn finish(self) -> Result<()> {
        if !self.ready()? {
            self.0.waitUntilCompleted();
            self.ready()?;
        }
        Ok(())
    }
    pub fn ready(&self) -> Result<bool> {
        match self.0.status() {
            MTLCommandBufferStatus::Completed => self.1.as_ref().map_or(Ok(true), |t| t.ready()),
            MTLCommandBufferStatus::Error => {
                anyhow::bail!("Metal command failed: {:?}", self.0.error())
            }
            _ => Ok(false),
        }
    }
}
impl Drop for Ticket {
    fn drop(&mut self) {
        if !matches!(
            self.0.status(),
            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
        ) {
            self.0.waitUntilCompleted();
        }
    }
}
pub(crate) struct Encoded(Object<dyn MTLCommandBuffer>, Option<Box<Ticket>>);
impl Gpu {
    pub fn submit(&self, encode: impl FnOnce(&mut Compute<'_>) -> Result<()>) -> Result<Ticket> {
        Ok(self.encode(encode)?.submit())
    }
    /// Discover the exact functions used by common batch shapes without
    /// executing the graph or lending the model's buffers to compiler threads.
    pub fn prepare(&self, plan: impl FnOnce(&mut Compute<'_>) -> Result<()>) -> Result<()> {
        let mut functions = Functions::new();
        self.encode(|p| {
            p.preparing = Some(Functions::new());
            plan(p)?;
            functions = p.preparing.take().unwrap();
            Ok(())
        })?;
        let (device, libraries) = (&self.device, &self.libraries);
        let compiled =
            library::compile_batch(functions.into_iter().collect(), |(name, constants)| {
                let pipeline = libraries.specialize(device, &name, &constants)?;
                Ok((name, constants, pipeline))
            })?;
        let mut cache = self.pipelines.borrow_mut();
        for (name, constants, pipeline) in compiled {
            cache.entry(name).or_default().insert(constants, pipeline);
        }
        Ok(())
    }
    pub fn encode(&self, encode: impl FnOnce(&mut Compute<'_>) -> Result<()>) -> Result<Encoded> {
        autoreleasepool(|_| {
            let command = self
                .queue
                .commandBuffer()
                .context("creating Metal command")?;
            let encoder = command
                .computeCommandEncoder()
                .context("creating Metal encoder")?;
            let mut pass = Compute {
                gpu: self,
                encoder,
                command,
                resources: None,
                overlap: false,
                prefix: None,
                preparing: None,
                pipelines: self.pipelines.borrow_mut(),
            };
            let result = encode(&mut pass);
            pass.encoder.endEncoding();
            result?;
            Ok(Encoded(pass.command, pass.prefix))
        })
    }
}
impl Encoded {
    pub fn submit(self) -> Ticket {
        autoreleasepool(|_| {
            let command = self.0;
            let owner = std::thread::current();
            let done =
                block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                    owner.unpark()
                });
            // SAFETY: Metal copies the block. It captures only a thread
            // handle and never dereferences the callback's argument.
            unsafe {
                command.addCompletedHandler(block2::RcBlock::as_ptr(&done));
            }
            command.commit();
            Ticket(command, self.1)
        })
    }
}
