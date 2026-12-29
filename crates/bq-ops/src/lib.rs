//! Scalar reference for the fused Q4_K matrix-vector product.

use anyhow::{ensure, Result};
use bq_tensor::{Q4KMatrix, Q4_K_BYTES, Q4_K_ELEMENTS};
use half::f16;

mod unpack;
pub use unpack::{decode_row, gemv, IQ_GRIDS};

/// Accumulate in f64 so the reference does not depend on the GPU reduction order.
pub fn q4_k_gemv(w: Q4KMatrix<'_>, x: &[f32], y: &mut [f32]) -> Result<()> {
    ensure!(
        x.len() == w.cols() && y.len() == w.rows(),
        "GEMV shape mismatch"
    );
    let stride = w.blocks_per_row() * Q4_K_BYTES;
    let (inputs, _) = x.as_chunks::<Q4_K_ELEMENTS>();
    for (row, out) in w.bytes().chunks_exact(stride).zip(y) {
        let mut dot = 0.0_f64;
        let (blocks, _) = row.as_chunks::<Q4_K_BYTES>();
        for (block, input) in blocks.iter().zip(inputs) {
            let d = f16::from_le_bytes([block[0], block[1]]).to_f64();
            let dmin = f16::from_le_bytes([block[2], block[3]]).to_f64();
            let s = &block[4..16];
            let (groups, _) = input.as_chunks::<32>();
            for (g, values) in groups.iter().enumerate() {
                // Groups 4..7 borrow their top two bits from groups 0..3.
                let (scale, min) = if g < 4 {
                    (s[g] & 63, s[g + 4] & 63)
                } else {
                    let scale = (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
                    let min = (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
                    (scale, min)
                };
                let mul = d * f64::from(scale);
                let sub = dmin * f64::from(min);
                let start = 16 + (g / 2) * 32;
                let shift = (g % 2) * 4;
                for (i, &v) in values.iter().enumerate() {
                    let q = (block[start + i] >> shift) & 15;
                    dot += (mul * f64::from(q) - sub) * f64::from(v);
                }
            }
        }
        *out = dot as f32;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_both_nibbles_and_the_high_bits_of_all_scales() {
        let mut block = [0x93; Q4_K_BYTES];
        block[..4].copy_from_slice(&[0, 0x38, 0, 0x34]); // d = 1/2, dmin = 1/4
        let scales = [1u8, 17, 0, 63, 16, 35, 53, 7];
        let mins = [2u8, 0, 7, 21, 51, 40, 19, 4];
        for i in 0..4 {
            block[4 + i] = scales[i] | ((scales[4 + i] >> 4) << 6);
            block[8 + i] = mins[i] | ((mins[4 + i] >> 4) << 6);
            block[12 + i] = (scales[4 + i] & 15) | ((mins[4 + i] & 15) << 4);
        }
        let w = Q4KMatrix::new(&block, 1, 256).unwrap();
        for g in 0..8 {
            let mut x = [0.0; 256];
            x[32 * g + 31] = 1.0;
            let mut out = [0.0];
            q4_k_gemv(w, &x, &mut out).unwrap();
            let q = if g % 2 == 0 { 3.0 } else { 9.0 };
            assert_eq!(
                out[0],
                0.5 * f32::from(scales[g]) * q - 0.25 * f32::from(mins[g])
            );
        }
        assert!(q4_k_gemv(w, &[0.0; 255], &mut [0.0]).is_err());
        assert!(q4_k_gemv(w, &[0.0; 256], &mut []).is_err());
    }

    #[test]
    fn advances_input_blocks_and_weight_rows_independently() {
        let mut data = [0; 4 * Q4_K_BYTES];
        let (blocks, _) = data.as_chunks_mut::<Q4_K_BYTES>();
        for (i, block) in blocks.iter_mut().enumerate() {
            block[1] = 0x3c; // d = 1
            block[4] = 1;
            block[16] = (i + 1) as u8;
        }
        let w = Q4KMatrix::new(&data, 2, 512).unwrap();
        let mut x = [0.0; 512];
        x[0] = 1.0;
        x[256] = -2.0;
        let mut out = [0.0; 2];
        q4_k_gemv(w, &x, &mut out).unwrap();
        assert_eq!(out, [-3.0, -5.0]);
    }
}
