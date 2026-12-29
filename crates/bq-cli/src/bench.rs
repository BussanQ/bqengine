use std::time::Instant;

use anyhow::{ensure, Context, Result};
use bq_formats::Gguf;
use bq_metal::Metal;
use bq_ops::q4_k_gemv;
use bq_tensor::{Kind, Matrix, Q4KMatrix, Q4_K_BYTES};

use crate::BenchArgs;

fn device() -> Result<Metal> {
    let gpu = Metal::new()?;
    println!(
        "{} {}  Metal={}  SIMD={}  unified_memory={}  recommended_working_set={:.2} GiB",
        std::env::consts::OS,
        std::env::consts::ARCH,
        gpu.name(),
        gpu.simd_width(),
        gpu.unified_memory(),
        gpu.recommended_working_set() as f64 / (1u64 << 30) as f64,
    );
    Ok(gpu)
}

fn synthetic(rows: usize, cols: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0; Q4KMatrix::byte_len(rows, cols)?];
    let mut seed = 42u32;
    for block in bytes.as_chunks_mut::<Q4_K_BYTES>().0 {
        block[..4].copy_from_slice(&[0, 0x0c, 0, 0x14]); // d = 2^-12, dmin = 2^-10
        for v in &mut block[4..] {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (seed >> 24) as u8;
        }
    }
    Ok(bytes)
}

fn input(cols: usize) -> Vec<f32> {
    (0..cols)
        .map(|i| ((i * 37 + 11) % 257) as f32 / 128.0 - 1.0)
        .collect()
}

fn check(reference: &[f32], actual: &[f32]) -> Result<f32> {
    ensure!(reference.len() == actual.len(), "output length mismatch");
    let mut max_abs = 0.0f32;
    for (i, (&a, &b)) in reference.iter().zip(actual).enumerate() {
        let err = (a - b).abs();
        ensure!(
            a.is_finite() && b.is_finite() && err <= 1e-4 + 1e-4 * a.abs(),
            "GEMV mismatch at row {i}: reference={a}, Metal={b}, abs_error={err}"
        );
        max_abs = max_abs.max(err);
    }
    Ok(max_abs)
}

pub fn doctor() -> Result<()> {
    let gpu = device()?;
    let bytes = synthetic(3, 512)?;
    let w = Q4KMatrix::new(&bytes, 3, 512)?;
    let x = input(w.cols());
    let mut reference = [0.0; 3];
    let mut actual = [0.0; 3];
    q4_k_gemv(w, &x, &mut reference)?;
    gpu.prepare(w, &x)?.run(&mut actual)?;
    let error = check(&reference, &actual)?;
    println!("Metal Q4_K GEMV self-test OK  max_abs_error={error:.6e}");
    Ok(())
}

pub fn run(args: BenchArgs) -> Result<()> {
    if args.synthetic {
        println!("source=synthetic  seed=42");
        let bytes = synthetic(4096, 4096)?;
        return measure(Matrix::new(&bytes, Kind::Q4K, 4096, 4096)?, &args);
    }
    let path = args.model.as_deref().context("missing --model")?;
    let name = args.tensor.as_deref().context("missing --tensor")?;
    let file = Gguf::open(path)?;
    let w = file.matrix(name, args.expert)?;
    println!(
        "source={}  tensor={name}  expert={:?}",
        path.display(),
        args.expert
    );
    measure(w, &args)
}

fn timed(f: impl FnOnce() -> Result<()>) -> Result<f64> {
    let start = Instant::now();
    f()?;
    Ok(start.elapsed().as_secs_f64() * 1e3)
}

fn measure(w: Matrix<'_>, args: &BenchArgs) -> Result<()> {
    let gpu = device()?;
    let x = input(w.cols());
    let mut reference = vec![0.0; w.rows()];
    let mut actual = vec![0.0; w.rows()];
    let mut dispatch = gpu.prepare_matrix(w, &x)?;
    let mut cpu_ms = Vec::new();
    let mut metal_ms = Vec::new();
    let mut worst = 0.0f32;
    println!(
        "{} GEMV  rows={}  cols={}  warmup={}  runs={}",
        w.kind().label(),
        w.rows(),
        w.cols(),
        args.warmup,
        args.runs
    );
    // Alternate the order, excluding compilation, buffer setup and verification from timing.
    let warmup = u64::from(args.warmup);
    for i in 0..warmup + u64::from(args.runs) {
        let mut cpu = || {
            timed(|| match w.kind() {
                Kind::Q4K => q4_k_gemv(
                    Q4KMatrix::new(w.bytes(), w.rows(), w.cols())?,
                    &x,
                    &mut reference,
                ),
                _ => bq_ops::gemv(w, &x, &mut reference),
            })
        };
        let mut metal = || timed(|| dispatch.run(&mut actual));
        let (a, b) = if i % 2 == 0 {
            (cpu()?, metal()?)
        } else {
            let b = metal()?;
            (cpu()?, b)
        };
        worst = worst.max(check(&reference, &actual)?);
        if i >= warmup {
            cpu_ms.push(a);
            metal_ms.push(b);
        }
    }
    println!("max_abs_error={worst:.6e}");
    report("Rust scalar (f64 accumulation)", &mut cpu_ms);
    report("Metal (submit + wait + readback)", &mut metal_ms);
    Ok(())
}

fn percentiles(samples: &mut [f64]) -> (f64, f64) {
    samples.sort_unstable_by(f64::total_cmp);
    let n = samples.len();
    let median = (samples[(n - 1) / 2] + samples[n / 2]) / 2.0;
    let p95 = samples[(n * 95).div_ceil(100) - 1];
    (median, p95)
}

fn report(label: &str, samples: &mut [f64]) {
    let (median, p95) = percentiles(samples);
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let variance = samples.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    println!(
        "{label}: median={median:.4} ms  p95={p95:.4} ms  stddev={:.4} ms",
        variance.sqrt()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_results() {
        assert!(check(&[1.0], &[1.00001]).is_ok());
        assert!(check(&[1.0], &[1.1]).is_err());
        assert!(check(&[f32::NAN], &[0.0]).is_err());
        assert!(check(&[1.0], &[f32::INFINITY]).is_err());
        assert!(check(&[1.0], &[]).is_err());
    }

    #[test]
    fn uses_midpoint_median_and_nearest_rank_p95() {
        let mut values: Vec<_> = (1..=20).rev().map(f64::from).collect();
        assert_eq!(percentiles(&mut values), (10.5, 19.0));
    }

    #[test]
    fn runs_real_metal_self_test() {
        doctor().unwrap();
    }
}
