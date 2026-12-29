//! Borrowed, row-major views over GGML quantized storage.

use anyhow::{ensure, Context, Result};

mod matrix;
pub use matrix::{Kind, Matrix};

pub const Q4_K_ELEMENTS: usize = 256;
// Two FP16 factors, twelve bytes of 6-bit scales/minima, then 128 packed bytes.
pub const Q4_K_BYTES: usize = 2 * 2 + 12 + 128;

#[derive(Clone, Copy, Debug)]
pub struct Q4KMatrix<'a> {
    bytes: &'a [u8],
    rows: usize,
    cols: usize,
}

impl<'a> Q4KMatrix<'a> {
    pub fn byte_len(rows: usize, cols: usize) -> Result<usize> {
        ensure!(rows > 0 && cols > 0, "empty Q4_K matrix");
        ensure!(
            cols.is_multiple_of(Q4_K_ELEMENTS),
            "Q4_K width {cols} is not a multiple of 256"
        );
        rows.checked_mul(cols / Q4_K_ELEMENTS)
            .and_then(|n| n.checked_mul(Q4_K_BYTES))
            .context("Q4_K matrix size overflows usize")
    }

    pub fn new(bytes: &'a [u8], rows: usize, cols: usize) -> Result<Self> {
        let expected = Self::byte_len(rows, cols)?;
        ensure!(
            bytes.len() == expected,
            "expected {expected} Q4_K bytes, got {}",
            bytes.len()
        );
        Ok(Self { bytes, rows, cols })
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn blocks_per_row(&self) -> usize {
        self.cols / Q4_K_ELEMENTS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_storage_before_exposing_a_view() {
        assert_eq!(Q4KMatrix::byte_len(3, 512).unwrap(), 864);
        assert!(Q4KMatrix::byte_len(usize::MAX, 256).is_err());
        assert!(Q4KMatrix::byte_len(0, 256).is_err());
        assert!(Q4KMatrix::byte_len(1, 255).is_err());
        assert!(Q4KMatrix::new(&[0; 143], 1, 256).is_err());
        assert!(Q4KMatrix::new(&[0; 145], 1, 256).is_err());
    }
}
