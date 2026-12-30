//! Link the in-tree Metal graphs. Only bq-models exposes a safe interface.
#![no_std]

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use core::ffi::{c_char, CStr};
    unsafe extern "C" {
        fn bq_graph_compile(error: *mut c_char, capacity: usize) -> usize;
    }

    #[test]
    fn embedded_metal_compiles_without_weights() {
        let mut message = [0 as c_char; 8192];
        // SAFETY: The buffer remains writable for the whole call and is NUL-terminated.
        let n = unsafe { bq_graph_compile(message.as_mut_ptr(), message.len()) };
        let diagnostic = unsafe { CStr::from_ptr(message.as_ptr()) }
            .to_str()
            .unwrap_or("invalid compiler message");
        assert!(n > 100, "{n} functions, {diagnostic}");
    }
}
