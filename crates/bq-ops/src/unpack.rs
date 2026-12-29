//! Decode selected rows (including PLE) without materializing a float matrix.
use anyhow::{ensure, Result};
use bq_tensor::{Kind, Matrix};
use half::{bf16, f16};

const NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
fn fp(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// See grids/README.md for offsets. Buffer 13 holds the same bytes on Metal.
pub static IQ_GRIDS: &[u8; 31744] = include_bytes!("../grids/iq.bin");

fn u16_at(b: &[u8], i: usize) -> usize {
    u16::from_le_bytes([b[i], b[i + 1]]) as usize
}
fn u32_at(b: &[u8], i: usize) -> usize {
    u16_at(b, i) | u16_at(b, i + 2) << 16
}

fn iq_block(kind: Kind, b: &[u8], out: &mut [f32]) {
    let d = fp(b);
    for (i, chunk) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let (group, part) = (i / 4, i % 4);
        if kind == Kind::Iq1S {
            let meta = u16_at(b, 34 + group * 2);
            let code = b[2 + i] as usize | (((meta >> (3 * part)) & 7) << 8);
            let factor = d * (1 + 2 * ((meta >> 12) & 7)) as f32;
            let delta = if meta & 0x8000 == 0 { 0.125 } else { -0.125 };
            for (j, a) in chunk.iter_mut().enumerate() {
                *a = factor * (IQ_GRIDS[code * 8 + j] as i8 as f32 + delta);
            }
            continue;
        }
        let (base, signs, scale) = match kind {
            Kind::Iq2Xxs | Kind::Iq3Xxs => {
                let offset = if kind == Kind::Iq2Xxs {
                    6 + 8 * group
                } else {
                    66 + 4 * group
                };
                let meta = u32_at(b, offset);
                (
                    16384 + 8 * (b[2 + 8 * group + part] as usize),
                    (meta >> (part * 7)) & 127,
                    meta >> 28,
                )
            }
            Kind::Iq2Xs => {
                let meta = u16_at(b, 2 + 2 * i);
                (
                    18432 + 8 * (meta & 511),
                    meta >> 9,
                    (b[66 + group] as usize >> (4 * (part / 2))) & 15,
                )
            }
            Kind::Iq2S => {
                let code = b[2 + i] as usize | (((b[66 + group] as usize >> (2 * part)) & 3) << 8);
                (
                    22528 + 8 * code,
                    b[34 + i] as usize,
                    (b[74 + group] as usize >> (4 * (part / 2))) & 15,
                )
            }
            _ => unreachable!(),
        };
        let mask = if kind == Kind::Iq2S {
            signs
        } else {
            signs | ((signs.count_ones() as usize & 1) << 7)
        };
        let factor = d * (scale as f32 + 0.5) * if kind == Kind::Iq3Xxs { 0.5 } else { 0.25 };
        for (j, a) in chunk.iter_mut().enumerate() {
            let index = if kind == Kind::Iq3Xxs {
                30720 + 4 * b[2 + 2 * i + j / 4] as usize + j % 4
            } else {
                base + j
            };
            let value = IQ_GRIDS[index] as f32 * factor;
            *a = if mask & (1 << j) == 0 { value } else { -value };
        }
    }
}

pub fn decode_row(m: Matrix<'_>, index: usize, out: &mut [f32]) -> Result<()> {
    ensure!(out.len() == m.cols(), "row width mismatch");
    let row = m.row(index)?;
    let kind = m.kind();
    let (n, bytes) = kind.block();
    for (b, v) in row.chunks_exact(bytes).zip(out.chunks_exact_mut(n)) {
        match kind {
            Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq3Xxs | Kind::Iq1S | Kind::Iq2S => {
                iq_block(kind, b, v)
            }
            Kind::Q2_0 => {
                let d = fp(b);
                for (j, x) in v.iter_mut().enumerate() {
                    *x = d * (((b[2 + j / 4] >> (2 * (j % 4))) & 3) as f32 - 1.);
                }
            }
            Kind::NvFp4 => {
                const E2M1: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
                for (g, sub) in v.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    let (e, m) = ((b[g] >> 3) & 15, (b[g] & 7) as f32);
                    let scale = if b[g] == 127 {
                        0.
                    } else if e == 0 {
                        m / 512.
                    } else {
                        (1. + m / 8.) * 2f32.powi(e as i32 - 7)
                    };
                    for (j, x) in sub.iter_mut().enumerate() {
                        let q = (b[4 + g * 8 + j % 8] >> (4 * (j / 8))) & 15;
                        *x = scale * E2M1[(q & 7) as usize] * if q < 8 { 1. } else { -1. };
                    }
                }
            }
            Kind::Iq4Xs => {
                for (g, sub) in v.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let lo = (b[4 + g / 2] >> (4 * (g % 2))) & 15;
                    let hi = (u16_at(b, 2) >> (2 * g)) & 3;
                    let scale = fp(b) * ((lo as usize + 16 * hi) as f32 - 32.);
                    for (j, x) in sub.iter_mut().enumerate() {
                        let idx = (b[8 + g * 16 + j % 16] >> (4 * (j / 16))) & 15;
                        *x = scale * NL[idx as usize] as f32;
                    }
                }
            }
            Kind::F32 => v[0] = f32::from_le_bytes(b.try_into()?),
            Kind::F16 => v[0] = fp(b),
            Kind::BF16 => v[0] = bf16::from_le_bytes(b.try_into()?).to_f32(),
            Kind::Q8_0 => {
                let d = fp(b);
                for (a, q) in v.iter_mut().zip(&b[2..]) {
                    *a = d * (*q as i8 as f32);
                }
            }
            Kind::Q4_0 | Kind::Iq4Nl => {
                let d = fp(b);
                for (j, a) in v.iter_mut().enumerate() {
                    let q = (b[2 + j % 16] >> (4 * (j / 16))) & 15;
                    *a = d * if kind == Kind::Q4_0 {
                        q as f32 - 8.0
                    } else {
                        NL[q as usize] as f32
                    };
                }
            }
            Kind::Q4K | Kind::Q5K => {
                let (d, min) = (fp(b), fp(&b[2..]));
                let s = &b[4..16];
                let five = kind == Kind::Q5K;
                let q = &b[if five { 48 } else { 16 }..];
                for (g, group) in v.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let (scale, z) = if g < 4 {
                        (s[g] & 63, s[g + 4] & 63)
                    } else {
                        (
                            (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4),
                            (s[g + 4] >> 4) | ((s[g] >> 6) << 4),
                        )
                    };
                    for (j, a) in group.iter_mut().enumerate() {
                        let mut x = (q[32 * (g / 2) + j] >> (4 * (g % 2))) & 15;
                        if five {
                            x |= ((b[16 + j] >> g) & 1) << 4;
                        }
                        *a = d * scale as f32 * x as f32 - min * z as f32;
                    }
                }
            }
            Kind::Q6K => {
                let d = fp(&b[208..]);
                for (j, a) in v.iter_mut().enumerate() {
                    let lo = (b[j / 128 * 64 + j % 64] >> (j / 64 % 2 * 4)) & 15;
                    let hi = (b[128 + j / 128 * 32 + j % 32] >> (j / 32 % 4 * 2)) & 3;
                    *a = d * (b[192 + j / 16] as i8 as f32) * ((lo + 16 * hi) as f32 - 32.0);
                }
            }
        }
    }
    Ok(())
}

pub fn gemv(m: Matrix<'_>, x: &[f32], y: &mut [f32]) -> Result<()> {
    ensure!(
        x.len() == m.cols() && y.len() == m.rows(),
        "GEMV shape mismatch"
    );
    let mut w = vec![0.0; m.cols()];
    for (i, v) in y.iter_mut().enumerate() {
        decode_row(m, i, &mut w)?;
        *v = w
            .iter()
            .zip(x)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum::<f64>() as f32;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    // Fixed reference rows produced independently with GGML's to_float.
    #[test]
    fn inkling_mixed_quantization_reference_rows() -> Result<()> {
        for (kind, expected) in [
            (Kind::Iq1S, 0x27c5041c57810000u64),
            (Kind::Iq2Xxs, 0x03e6269460d0c000u64),
            (Kind::Iq2Xs, 0x84f0433ab3c90000u64),
            (Kind::Iq2S, 0xe619ca1760464000u64),
            (Kind::Iq3Xxs, 0x79e0bb7863e08000u64),
            (Kind::Iq4Xs, 0x90e80c2313359000u64),
            (Kind::Q2_0, 0xcdd32a5ad0000000u64),
            (Kind::NvFp4, 0x62731abf1a000000u64),
        ] {
            let (width, size) = kind.block();
            assert_eq!(Kind::try_from(kind as u32)?, kind);
            assert!(kind.stride(width - 1).is_err());
            let mut block: Vec<_> = (0..size).map(|i| (37 * i + 13) as u8).collect();
            if kind != Kind::NvFp4 {
                block[..2].copy_from_slice(&[0, 0x38]);
            }
            let bytes = block.repeat(256 / width);
            let matrix = Matrix::new(&bytes, kind, 256, 1)?;
            let mut out = [0.; 256];
            decode_row(matrix, 0, &mut out)?;
            let hash = out.into_iter().fold(0u64, |h, v| {
                h.wrapping_mul(0x100000001b3).wrapping_add(if v == 0. {
                    0
                } else {
                    u64::from(v.to_bits())
                })
            });
            assert_eq!(hash, expected, "{kind:?}");
        }
        Ok(())
    }
    #[test]
    fn packed_high_bits_and_signed_scales() {
        let mut data = [0; 210];
        data[208..].copy_from_slice(&[0, 0x3c]);
        data[192..208].fill(255);
        data[128] = 0b11100100;
        data[0] = 0x42;
        let mut row = [0.; 256];
        decode_row(Matrix::new(&data, Kind::Q6K, 256, 1).unwrap(), 0, &mut row).unwrap();
        assert_eq!([row[0], row[32], row[64], row[96]], [30., 16., -4., -16.]);
        let mut data = [0; 176];
        data[1] = 0x3c;
        data[4] = 1;
        data[16] = 1;
        data[48] = 2;
        decode_row(Matrix::new(&data, Kind::Q5K, 256, 1).unwrap(), 0, &mut row).unwrap();
        assert_eq!(row[0], 18.);
        let mut data = [0; 18];
        data[1] = 0x3c;
        data[2] = 0xf0;
        decode_row(
            Matrix::new(&data, Kind::Iq4Nl, 32, 1).unwrap(),
            0,
            &mut row[..32],
        )
        .unwrap();
        assert_eq!([row[0], row[16]], [-127., 113.]);
    }
}
