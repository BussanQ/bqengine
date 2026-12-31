//! Metal exposes a device registry ID but no GPU core count. Read the
//! optional scheduling hint from IOKit. A missing hint only changes tiling.
use objc2::{rc::Retained, runtime::AnyObject};
use objc2_foundation::{NSNumber, NSString};
use std::{
    ffi::{c_char, c_void},
    ptr,
};

#[link(name = "IOKit", kind = "framework")]
extern "C" {
    fn IORegistryEntryIDMatching(id: u64) -> *mut c_void;
    fn IOServiceGetMatchingService(port: u32, matching: *mut c_void) -> u32;
    fn IORegistryEntryCreateCFProperty(
        entry: u32,
        key: *const NSString,
        allocator: *const c_void,
        options: u32,
    ) -> *mut AnyObject;
    fn IORegistryEntryGetParentEntry(entry: u32, plane: *const c_char, parent: *mut u32) -> i32;
    fn IOObjectRelease(entry: u32) -> i32;
}

pub(super) fn cores(id: u64) -> Option<usize> {
    let key = NSString::from_str("gpu-core-count");
    // SAFETY: matching consumes its dictionary. Each acquired IOKit object
    // is released exactly once, and Create returns a retained CF value.
    unsafe {
        let matching = IORegistryEntryIDMatching(id);
        if matching.is_null() {
            return None;
        }
        let mut entry = IOServiceGetMatchingService(0, matching);
        for level in 0..4 {
            if entry == 0 {
                break;
            }
            let value = Retained::from_raw(IORegistryEntryCreateCFProperty(
                entry,
                Retained::as_ptr(&key),
                ptr::null(),
                0,
            ));
            let count = value
                .as_ref()
                .and_then(|v| v.downcast_ref::<NSNumber>())
                .map(|v| v.unsignedIntegerValue())
                .filter(|n| (1..=1024).contains(n));
            let mut parent = 0;
            if count.is_none() && level < 3 {
                IORegistryEntryGetParentEntry(entry, c"IOService".as_ptr(), &mut parent);
            }
            IOObjectRelease(entry);
            if count.is_some() {
                return count;
            }
            entry = parent;
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Pressure {
    Normal,
    Warning,
    Critical,
}

/// Sample the same pressure levels that Darwin publishes for the dispatch
/// memory pressure source. A system without this hint still has the hard
/// device budget enforced in Gpu::alloc.
pub(super) fn pressure() -> Pressure {
    let mut level = 0u32;
    let mut size = size_of_val(&level);
    // SAFETY: the zero-terminated constant is a valid sysctl name, and
    // the kernel may only write at most size bytes into the u32.
    let status = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            std::ptr::from_mut(&mut level).cast(),
            &mut size,
            ptr::null_mut(),
            0,
        )
    };
    match (status, size == size_of_val(&level), level) {
        (0, true, 4) => Pressure::Critical,
        (0, true, 2) => Pressure::Warning,
        _ => Pressure::Normal,
    }
}

pub(super) fn working_set(recommended: u64, limit: u64) -> u64 {
    let safe = recommended.saturating_sub((recommended / 50).max(1 << 30));
    if limit != 0 {
        return safe.min(limit);
    }
    let mut physical = 0u64;
    let mut bytes = size_of_val(&physical);
    // SAFETY: the pointer arguments describe a writable u64 and its
    // capacity. This read requests no replacement value from sysctl.
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            std::ptr::from_mut(&mut physical).cast(),
            &mut bytes,
            ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && bytes == size_of_val(&physical) && physical > 0 {
        safe.min(physical - physical / 10)
    } else {
        safe
    }
}
