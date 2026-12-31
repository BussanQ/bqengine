//! Owned, bounds-checked views. All accesses are copies. The worker never
//! lends a CPU slice to a caller while Metal could be writing the storage.
use super::{Gpu, Object};
use anyhow::{ensure, Context, Result};
use bytemuck::Pod;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor, MTLResource,
    MTLResourceOptions,
};
use std::{
    cell::{Cell, RefCell},
    mem::size_of_val,
    ptr,
    rc::{Rc, Weak},
};

pub(crate) struct Memory {
    pub(crate) budget: usize,
    pub(crate) used: Cell<usize>,
    pub(crate) peak: Cell<usize>,
    loading: RefCell<Option<Vec<Weak<Allocation>>>>,
}
impl Memory {
    pub(super) fn new(budget: usize) -> Self {
        Self {
            budget,
            used: Cell::new(0),
            peak: Cell::new(0),
            loading: RefCell::default(),
        }
    }
}

/// Track only the construction of the model. Weak references allow
/// all transient repacking buffers and their file maps to be released
/// immediately. Lane allocations and cached pages are accounted separately.
pub(crate) struct Loading<'a>(&'a Gpu);
pub(crate) struct Residency(Object<dyn MTLResidencySet>);

impl Gpu {
    pub(crate) fn loading(&self) -> Loading<'_> {
        self.memory.loading.replace(Some(Vec::new()));
        Loading(self)
    }
}
impl Drop for Loading<'_> {
    fn drop(&mut self) {
        self.0.memory.loading.take();
    }
}
impl Loading<'_> {
    pub(crate) fn finish(self) -> Option<Residency> {
        let gpu = self.0;
        if gpu.pressure() != super::Pressure::Normal {
            return None;
        }
        // This is a performance hint. Direct bindings and useResources
        // still cover every command when a set cannot be created.
        let set = gpu
            .device
            .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
            .ok()?;
        for buffer in gpu.memory.loading.take()?.iter().filter_map(Weak::upgrade) {
            set.addAllocation(ProtocolObject::from_ref(&*buffer.object));
        }
        set.commit();
        set.requestResidency();
        Some(Residency(set))
    }
}
impl Residency {
    pub(crate) fn renew(&self) {
        self.0.requestResidency();
    }
}
impl Drop for Residency {
    fn drop(&mut self) {
        self.0.endResidency();
    }
}

struct Allocation {
    memory: Rc<Memory>,
    object: Object<dyn MTLBuffer>,
    bytes: usize,
    address: u64,
    host: ptr::NonNull<u8>,
    mapped: bool,
}
impl Drop for Allocation {
    fn drop(&mut self) {
        self.memory.used.set(self.memory.used.get() - self.bytes);
    }
}

#[derive(Clone)]
pub(crate) struct Buf {
    allocation: Rc<Allocation>,
    pub(super) offset: usize,
    pub(crate) len: usize,
}

impl Buf {
    #[inline]
    pub(super) fn object(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.allocation.object
    }

    #[inline]
    pub(crate) fn view(&self, offset: usize, len: usize) -> Self {
        assert!(
            len > 0 && offset <= self.len && len <= self.len - offset,
            "invalid Metal buffer view at {offset} for {len} of {} bytes",
            self.len
        );
        Self {
            allocation: self.allocation.clone(),
            offset: self.offset + offset,
            len,
        }
    }

    pub(crate) fn at(&self, offset: usize) -> Self {
        self.view(offset, self.len - offset)
    }

    #[inline]
    pub(crate) fn address(&self) -> u64 {
        self.allocation.address + self.offset as u64
    }

    #[inline]
    fn ptr(&self, offset: usize, len: usize) -> *mut u8 {
        assert!(
            offset <= self.len && len <= self.len - offset,
            "invalid Metal buffer access at {offset} for {len} of {} bytes",
            self.len
        );
        // SAFETY: all graph allocations have shared storage. Buf retains
        // the parent. The bounds check also covers all nested subviews.
        unsafe { self.allocation.host.as_ptr().add(self.offset + offset) }
    }

    #[inline]
    fn writable(&self, offset: usize, len: usize) -> *mut u8 {
        assert!(
            !self.allocation.mapped,
            "attempted write into a mapped weight"
        );
        self.ptr(offset, len)
    }

    // The source is often an mmap that has not been faulted in yet.
    // Divide a large copy into disjoint slices before handing them to
    // workers, and join them all before the first GPU read.
    pub(crate) fn stage(&self, offset: usize, data: &[u8]) -> Result<()> {
        if data.len() < 8 << 20 {
            self.write_at(offset, data);
            return Ok(());
        }
        let chunk = data.len().div_ceil(8).next_multiple_of(16384);
        // SAFETY: exclusive access during weight preparation, no command in flight.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(self.writable(offset, data.len()), data.len())
        };
        std::thread::scope(|scope| -> Result<()> {
            for (to, from) in dst.chunks_mut(chunk).zip(data.chunks(chunk)) {
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || to.copy_from_slice(from))?;
            }
            Ok(())
        })
    }

    pub(crate) fn write<T: Pod>(&self, values: &[T]) {
        self.write_at(0, values)
    }

    pub(crate) fn write_at<T: Pod>(&self, offset: usize, values: &[T]) {
        let n = size_of_val(values);
        // SAFETY: no Rust slice into shared Metal storage is exposed.
        unsafe { ptr::copy_nonoverlapping(values.as_ptr().cast(), self.writable(offset, n), n) }
    }

    pub(crate) fn read<T: Pod>(&self, values: &mut [T]) {
        let n = size_of_val(values);
        // SAFETY: Pod accepts all bit patterns. The CPU destination is disjoint.
        unsafe { ptr::copy_nonoverlapping(self.ptr(0, n), values.as_mut_ptr().cast(), n) }
    }

    pub(crate) fn get<T: Pod>(&self, index: usize) -> T {
        let size = size_of::<T>();
        let offset = index.checked_mul(size).expect("buffer offset overflow");
        // SAFETY: the view is bounds checked, and the result is an owned copy.
        unsafe { self.ptr(offset, size).cast::<T>().read_unaligned() }
    }

    pub(crate) fn copy_from(&self, src: &Buf, bytes: usize) {
        // SAFETY: copy also handles overlapping regions in a single buffer.
        unsafe { ptr::copy(src.ptr(0, bytes), self.writable(0, bytes), bytes) }
    }

    pub(crate) fn clear(&self) {
        // SAFETY: all bytes belong to this live view.
        unsafe { self.writable(0, self.len).write_bytes(0, self.len) }
    }
}

impl Gpu {
    pub(crate) fn alloc(&self, len: usize) -> Result<Buf> {
        let available = self.memory.budget.saturating_sub(self.memory.used.get());
        ensure!(
            len > 0 && len <= self.device.maxBufferLength() && len <= available,
            "Metal allocation of {len} bytes exceeds available budget ({available} bytes)"
        );
        let object = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .with_context(|| format!("allocating {len} bytes of shared Metal memory"))?;
        self.track(object, len, 0, false)
    }
    /// Read-only input to gguf_repack. The Metal deallocator holds the
    /// underlying file even if the submitter releases the last Buf first.
    pub(crate) fn map_read_only(
        &self,
        pages: bq_formats::WeightPages,
        len: usize,
    ) -> Result<Option<Buf>> {
        let bytes = pages.bytes().len();
        let offset = pages.tensor_offset();
        if !offset.is_multiple_of(16)
            || bytes > self.max_buffer()
            || bytes > self.memory.budget.saturating_sub(self.memory.used.get())
        {
            return Ok(None);
        }
        ensure!(
            offset <= bytes && len <= bytes - offset,
            "weight view too large"
        );
        let data = ptr::NonNull::from(&pages.bytes()[0]).cast();
        let release = block2::RcBlock::new(move |_: ptr::NonNull<std::ffi::c_void>, _: usize| {
            let _keep_alive = &pages;
        });
        // SAFETY: the span consists of complete, page-aligned pages
        // from one read-only mmap. It is bound exclusively to device
        // const arguments. The copied completion block retains the map.
        let object = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    data,
                    bytes,
                    MTLResourceOptions::StorageModeShared,
                    Some(&release),
                )
        };
        object.map(|b| self.track(b, len, offset, true)).transpose()
    }
    fn track(
        &self,
        object: Object<dyn MTLBuffer>,
        len: usize,
        offset: usize,
        mapped: bool,
    ) -> Result<Buf> {
        let available = self.memory.budget.saturating_sub(self.memory.used.get());
        let bytes = object.allocatedSize().max(object.length());
        ensure!(
            bytes <= available,
            "aligned Metal allocation exceeds memory budget"
        );
        let used = self.memory.used.get() + bytes;
        self.memory.used.set(used);
        self.memory.peak.set(used.max(self.memory.peak.get()));
        // A shared allocation keeps its CPU and GPU addresses for the
        // lifetime of the Metal object retained by Allocation.
        let address = object.gpuAddress();
        let host = object.contents().cast::<u8>();
        let allocation = Rc::new(Allocation {
            memory: self.memory.clone(),
            object,
            bytes,
            address,
            host,
            mapped,
        });
        if let Some(buffers) = self.memory.loading.borrow_mut().as_mut() {
            buffers.push(Rc::downgrade(&allocation));
        }
        Ok(Buf {
            allocation,
            offset,
            len,
        })
    }

    pub(crate) fn upload<T: Pod>(&self, values: &[T]) -> Result<Buf> {
        let buf = self.alloc(size_of_val(values))?;
        buf.write(values);
        Ok(buf)
    }
}
