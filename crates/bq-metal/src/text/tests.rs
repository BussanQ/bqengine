use super::{
    gpu::{get, put, Gpu},
    KvFormat, Work,
};
use anyhow::Result;
use bq_tensor::{Kind, Matrix};

#[test]
fn tiled_projections_match_serial_rows_and_cpu() -> Result<()> {
    let gpu = Gpu::new(KvFormat::Bf16)?;
    let (rows, cols, n) = (11, 2048, 17);
    let x: Vec<f32> = (0..cols * (n + 1))
        .map(|j| ((j * 19 + j / 7) % 79) as f32 / 41. - 1.)
        .collect();
    let input = gpu.metal.upload(&x)?;
    let y = gpu.floats(n * rows)?;
    for kind in [Kind::Q8_0, Kind::Q6K, Kind::BF16] {
        let mut raw: Vec<u8> = (0..kind.stride(cols)? * rows)
            .map(|j| (j * 83 + j / 25) as u8)
            .collect();
        for b in raw.chunks_exact_mut(kind.block().1) {
            match kind {
                Kind::Q8_0 => b[1] = 0x18,
                Kind::Q6K => b[209] = 0x04,
                Kind::BF16 => b[1] = 0x3d,
                _ => unreachable!(),
            }
        }
        let m = Matrix::new(&raw, kind, cols, rows)?;
        let w = gpu.linear(m, rows)?;
        let mut expected = vec![0.; n * rows];
        for t in 0..n {
            gpu.execute(1, |p| p.rows(&w, &input, &y, t + 1, 1))?;
            get(&y, 0, &mut expected[t * rows..(t + 1) * rows]);
            let mut reference = vec![0.; rows];
            bq_ops::gemv(m, &x[(t + 1) * cols..(t + 2) * cols], &mut reference)?;
            for (&a, &b) in reference.iter().zip(&expected[t * rows..]) {
                assert!(
                    (a - b).abs() < 1e-4 * (1. + a.abs()),
                    "{kind:?}: {a} vs {b}"
                );
            }
        }
        for batch in [2, 3, 4, 5, 7, 8, 13, 17] {
            gpu.execute(batch, |p| p.rows(&w, &input, &y, 1, batch))?;
            let mut result = vec![0.; batch * rows];
            get(&y, 0, &mut result);
            assert_eq!(result, expected[..batch * rows], "{kind:?} batch={batch}");
        }
    }
    Ok(())
}

#[test]
fn simdgroup_tiles_keep_row_order_and_mask_padding() -> Result<()> {
    let g = Gpu::new(KvFormat::Bf16)?;
    let (rows, cols, n) = (544, 512, 32);
    let x: Vec<f32> = (0..cols * (n + 1))
        .map(|i| ((i * 37 + i / 23) % 131) as f32 / 66. - 1.)
        .collect();
    let input = g.metal.upload(&x)?;
    let y = g.floats(n * rows)?;
    for kind in [Kind::Q8_0, Kind::BF16, Kind::Q6K] {
        let mut raw: Vec<u8> = (0..kind.stride(cols)? * rows)
            .map(|j| (j * 127 + j / 67) as u8)
            .collect();
        for b in raw.chunks_exact_mut(kind.block().1) {
            match kind {
                Kind::Q8_0 => b[1] = 0x0c,
                Kind::BF16 => b[1] = 0x3b,
                Kind::Q6K => b[209] = 0x01,
                _ => unreachable!(),
            }
        }
        let m = Matrix::new(&raw, kind, cols, rows)?;
        let w = g.linear(m, rows)?;
        let mut all = vec![0.; n * rows];
        g.execute(n, |p| p.rows(&w, &input, &y, 1, n))?;
        get(&y, 0, &mut all);
        for t in [0, 1, 7, 19, 31] {
            let mut cpu = vec![0.; rows];
            bq_ops::gemv(m, &x[(1 + t) * cols..(2 + t) * cols], &mut cpu)?;
            for (&a, &b) in cpu.iter().zip(&all[t * rows..]) {
                assert!(
                    (a - b).abs() < 1e-4 * (1. + a.abs()),
                    "{kind:?}: {a} vs {b}"
                );
            }
        }
        for (first, count) in [(0, 1), (29, 3), (3, 5), (5, 8), (7, 12), (1, 31)] {
            put(&y, 0, &vec![f32::NAN; n * rows]);
            g.execute(count, |p| p.rows(&w, &input, &y, 1 + first, count))?;
            let mut subset = vec![0.; n * rows];
            get(&y, 0, &mut subset);
            assert_eq!(
                subset[..count * rows],
                all[first * rows..(first + count) * rows],
                "{kind:?} {first}:{count}"
            );
            assert!(subset[count * rows..].iter().all(|x| x.is_nan()));
        }
    }
    Ok(())
}

#[test]
fn head_reordering_is_lossless_for_every_lane_and_scale() -> Result<()> {
    let g = Gpu::new(KvFormat::Bf16)?;
    let (rows, cols) = (96, 2048);
    let mut raw: Vec<u8> = (0..Kind::Q6K.stride(cols)? * (rows + 1))
        .map(|i| (i * 73 + i / 29 + i / 83) as u8)
        .collect();
    for (idx, block) in raw.as_chunks_mut::<210>().0.iter_mut().enumerate() {
        block[209] = (idx % 16) as u8;
    }
    let packed = g.linear(
        Matrix::new(
            &raw[..rows * Kind::Q6K.stride(cols)?],
            Kind::Q6K,
            cols,
            rows,
        )?,
        rows,
    )?;
    let plain = g.linear(Matrix::new(&raw, Kind::Q6K, cols, rows + 1)?, rows + 1)?;
    assert!(packed.packed_head && !plain.packed_head);
    let x = g.metal.upload(
        &(0..cols * 9)
            .map(|i| ((i * 13 + i / 97) % 211) as f32 / 100. - 1.)
            .collect::<Vec<_>>(),
    )?;
    let y = g.floats((rows + 1) * 8)?;
    let mut expected = vec![0.; (rows + 1) * 8];
    g.execute(8, |p| p.rows(&plain, &x, &y, 1, 8))?;
    get(&y, 0, &mut expected);
    for n in [1, 3, 7, 8] {
        g.execute(n, |p| p.rows(&packed, &x, &y, 1, n))?;
        let mut out = vec![0.; rows * n];
        get(&y, 0, &mut out);
        for (a, b) in out.chunks_exact(rows).zip(expected.chunks_exact(rows + 1)) {
            assert_eq!(a, &b[..rows]);
        }
    }
    Ok(())
}

#[test]
fn split_reductions_ignore_unrelated_padding_and_match_the_cpu() -> Result<()> {
    let g = Gpu::new(KvFormat::Bf16)?;
    for (kind, cols, rows) in [
        (Kind::Q8_0, 8192, 260),
        (Kind::Q8_0, 2048, 512),
        (Kind::BF16, 2048, 256),
        (Kind::F32, 2048, 256),
    ] {
        let mut raw: Vec<u8> = (0..kind.stride(cols)? * rows)
            .map(|i| (i * 127 + i / 13) as u8)
            .collect();
        for block in raw.chunks_exact_mut(kind.block().1) {
            match kind {
                Kind::Q8_0 => block[1] = 0x0f,
                Kind::BF16 => block[1] = 0x3b,
                Kind::F32 => block[3] = 0x3b,
                _ => unreachable!(),
            }
        }
        let m = Matrix::new(&raw, kind, cols, rows)?;
        let w = g.linear(m, rows)?;
        let x: Vec<_> = (0..cols * 10)
            .map(|i| ((i * 43 + i / 97) % 201) as f32 / 100. - 1.)
            .collect();
        let all = g.metal.upload(&x)?;
        let y = g.floats(rows * 9)?;
        let mut expected = vec![0.; rows * 9];
        g.execute(9, |p| p.rows(&w, &all, &y, 1, 9))?;
        get(&y, 0, &mut expected);
        for t in [0, 1, 7, 8] {
            let mut cpu = vec![0.; rows];
            bq_ops::gemv(m, &x[(t + 1) * cols..(t + 2) * cols], &mut cpu)?;
            for (&a, &b) in cpu.iter().zip(&expected[t * rows..]) {
                assert!((a - b).abs() < 1e-4 * (1. + a.abs()), "{kind:?} {a} vs {b}");
            }
        }
        for n in 1..=8 {
            let trimmed = g.metal.upload(&x[..(1 + n) * cols])?;
            put(&y, 0, &vec![f32::NAN; rows * 9]);
            g.execute(n, |p| p.rows(&w, &trimmed, &y, 1, n))?;
            let mut out = vec![0.; rows * 9];
            get(&y, 0, &mut out);
            assert_eq!(out[..n * rows], expected[..n * rows], "{kind:?} width {n}");
            assert!(out[n * rows..].iter().all(|v| v.is_nan()));
        }
    }
    Ok(())
}

#[test]
fn routed_experts_match_scalar_slices() -> Result<()> {
    check_routed(super::Activations::Fp32)?;
    check_routed(super::Activations::Bf16)
}

fn projection_input(g: &Gpu, x: &[f32]) -> Result<crate::Buffer> {
    if g.activations == super::Activations::Fp32 {
        return g.metal.upload(x);
    }
    // Use values representable by both formats so the same CPU reference applies.
    assert!(x.iter().all(|v| v.to_bits() & 0xffff == 0));
    g.metal.upload(
        &x.iter()
            .map(|v| (v.to_bits() >> 16) as u16)
            .collect::<Vec<_>>(),
    )
}

fn check_routed(act: super::Activations) -> Result<()> {
    let g = Gpu::with_activations(KvFormat::Bf16, act)?;
    let (tokens, rows, cols) = (17, 16, 512);
    let route = (0..tokens * 8)
        .map(|i| ((i * 7 + i / 8) % 11) as u32)
        .collect::<Vec<_>>();
    let work = Work::new(&g, tokens)?;
    put(
        &work.experts,
        0,
        &route
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect::<Vec<_>>(),
    );
    let x: Vec<f32> = (0..cols * 8 * tokens)
        .map(|i| ((i * 17 + i / 37) % 73) as f32 / 32. - 1.)
        .collect();
    let input = projection_input(&g, &x)?;
    let y = g.floats(8 * tokens * rows)?;
    for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K] {
        let bytes = kind.stride(cols)? * rows;
        let mut raw: Vec<u8> = (0..bytes * 11).map(|j| (j * 61 + j / 47) as u8).collect();
        for b in raw.chunks_exact_mut(kind.block().1) {
            if kind == Kind::Q6K {
                b[209] = 0x01;
            } else {
                b[1] = 0x03;
                b[3] = 0x04;
            }
        }
        let w = g.linear(Matrix::new(&raw, kind, cols, rows * 11)?, rows)?;
        for down in [false, true] {
            g.execute(tokens, |p| {
                p.group_experts(&work, &w, &w);
                p.routed(&w, &input, &y, &work, down);
            })?;
            let mut result = vec![0.; 8 * tokens * rows];
            get(&y, 0, &mut result);
            for n in [1, 2, 3, 4, 5, 6, 7, 8, 11, 16] {
                put(&y, 0, &vec![f32::NAN; tokens * 8 * rows]);
                g.execute(n, |p| {
                    p.group_experts(&work, &w, &w);
                    p.routed(&w, &input, &y, &work, down);
                })?;
                let mut subset = vec![0.; 8 * tokens * rows];
                get(&y, 0, &mut subset);
                assert_eq!(
                    subset[..n * 8 * rows],
                    result[..n * 8 * rows],
                    "{kind:?} grouped expert rounding, n={n}"
                );
                assert!(subset[n * 8 * rows..].iter().all(|x| x.is_nan()));
            }
            for (slot, &id) in route.iter().enumerate() {
                let begin = id as usize * bytes;
                let m = Matrix::new(&raw[begin..begin + bytes], kind, cols, rows)?;
                let i = if down { slot } else { slot / 8 };
                let mut cpu = vec![0.; rows];
                bq_ops::gemv(m, &x[i * cols..(i + 1) * cols], &mut cpu)?;
                for (&a, &b) in cpu.iter().zip(&result[slot * rows..]) {
                    assert!(
                        (a - b).abs() < 1e-4 * (1. + a.abs()),
                        "{kind:?}: {a} vs {b}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn expert_prefill_matches_scalar_and_all_partial_group_sizes() -> Result<()> {
    check_expert_prefill(super::Activations::Fp32)?;
    check_expert_prefill(super::Activations::Bf16)
}
fn check_expert_prefill(act: super::Activations) -> Result<()> {
    let g = Gpu::with_activations(KvFormat::Bf16, act)?;
    let (tokens, rows, cols) = (43, 32, 256);
    let work = Work::new(&g, tokens)?;
    let route: Vec<_> = (0..tokens * 8).map(|i| i % 8).collect();
    put(
        &work.experts,
        0,
        &route
            .iter()
            .map(|&v| f32::from_bits(v as u32))
            .collect::<Vec<_>>(),
    );
    let x: Vec<f32> = (0..cols * 8 * tokens)
        .map(|i| ((i * 17 + i / 37) % 73) as f32 / 32. - 1.)
        .collect();
    let input = projection_input(&g, &x)?;
    let y = g.floats(tokens * 8 * rows)?;
    for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K] {
        let bytes = kind.stride(cols)? * rows;
        let mut raw: Vec<u8> = (0..bytes * 8).map(|j| (j * 61 + j / 47) as u8).collect();
        for b in raw.chunks_exact_mut(kind.block().1) {
            if kind == Kind::Q6K {
                b[209] = 0x01;
            } else {
                b[1] = 0x03;
                b[3] = 0x04;
            }
        }
        let w = g.linear(Matrix::new(&raw, kind, cols, rows * 8)?, rows)?;
        for down in [false, true] {
            let run = |n| -> Result<Vec<f32>> {
                put(&y, 0, &vec![f32::NAN; tokens * 8 * rows]);
                g.execute_paths(n, &Default::default(), super::Phase::Prefill, |p| {
                    p.group_experts(&work, &w, &w);
                    p.routed(&w, &input, &y, &work, down);
                })?;
                let mut result = vec![0.; tokens * 8 * rows];
                get(&y, 0, &mut result);
                assert!(result[n * 8 * rows..].iter().all(|v| v.is_nan()));
                result.truncate(n * 8 * rows);
                Ok(result)
            };
            let all = run(tokens)?;
            for n in [1, 8, 9, 16, 17, 23, 24, 25, 31, 32, 33] {
                assert_eq!(run(n)?, all[..n * 8 * rows], "{kind:?} {n} {down}");
            }
            for (slot, &id) in route.iter().enumerate() {
                let begin = id * bytes;
                let m = Matrix::new(&raw[begin..begin + bytes], kind, cols, rows)?;
                let i = if down { slot } else { slot / 8 };
                let mut cpu = vec![0.; rows];
                bq_ops::gemv(m, &x[i * cols..(i + 1) * cols], &mut cpu)?;
                for (&a, &b) in cpu.iter().zip(&all[slot * rows..]) {
                    assert!(
                        (a - b).abs() < 1e-4 * (1. + a.abs()),
                        "{kind:?}: {a} vs {b}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn normalized_rows_keep_stream_weights_and_batch_independence() -> Result<()> {
    let g = Gpu::new(KvFormat::Bf16)?;
    for groups in [1, 4] {
        let n = 9;
        let width = groups * 2048;
        let mut values = (0..width * n)
            .map(|i| ((i * 139 + i / 7) % 503) as f32 / 50. - 5.)
            .collect::<Vec<_>>();
        values[width..width + 2048].fill(0.);
        let weights = (0..width)
            .map(|i| ((i * 43 + i / 11) % 73) as f32 / 20. - 1.)
            .collect::<Vec<_>>();
        let x = g.metal.upload(&values)?;
        let w = g.metal.upload(&weights)?;
        let y = g.floats(width * n)?;
        g.execute(n, |p| p.norm(&x, &w, &y, groups))?;
        let mut all = vec![0.; width * n];
        get(&y, 0, &mut all);
        for (i, row) in values.as_chunks::<2048>().0.iter().enumerate() {
            let inv = (row.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / 2048. + 1e-6)
                .sqrt()
                .recip();
            for (j, &x) in row.iter().enumerate() {
                let expected = x as f64 * inv * weights[(i % groups) * 2048 + j] as f64;
                assert!((all[i * 2048 + j] as f64 - expected).abs() < 2e-6);
            }
        }
        put(&y, 0, &vec![f32::NAN; width * n]);
        g.execute(1, |p| p.norm(&x, &w, &y, groups))?;
        let mut out = vec![0.; width * n];
        get(&y, 0, &mut out);
        assert_eq!(out[..width], all[..width]);
        assert!(out[width..].iter().all(|v| v.is_nan()));
    }
    Ok(())
}

#[test]
fn attention_chunks_keep_absolute_causal_rows_and_local_scratch() -> Result<()> {
    let g = Gpu::new(KvFormat::Fp32)?;
    let pos = 126;
    let n = super::state::ATTN_ROWS * 2 + 3;
    let b = Work::new(&g, pos + n)?;
    let mut data = vec![0.; (pos + n) * 1152];
    for (i, row) in data.as_chunks_mut::<1152>().0.iter_mut().enumerate() {
        row[512..768].fill(i as f32);
        row[768..1024].fill(-(i as f32));
    }
    let kv = g.metal.upload(&data)?;
    put(&b.query, 0, &vec![0.; n * 4096]);
    put(&b.qkvz, 0, &vec![0.; n * 8192]);
    put(&b.context, 0, &vec![f32::NAN; (n + 1) * 4096]);
    g.execute_paths(n, &Default::default(), super::Phase::Prefill, |p| {
        p.attend(&b, &kv, pos as u32, 256)
    })?;
    let mut out = vec![0.; (n + 1) * 4096];
    get(&b.context, 0, &mut out);
    for (i, row) in out.as_chunks::<4096>().0.iter().take(n).enumerate() {
        let expected = (pos + i) as f32 * 0.25;
        assert!(
            row[..2048].iter().all(|&x| (x - expected).abs() < 1e-4),
            "head 0 row {i}"
        );
        assert!(
            row[2048..].iter().all(|&x| (x + expected).abs() < 1e-4),
            "head 1 row {i}"
        );
    }
    assert!(out[n * 4096..].iter().all(|v| v.is_nan()));
    Ok(())
}

#[test]
fn grouped_attention_matches_nonuniform_reference_and_draft_wrap() -> Result<()> {
    // All inputs are exactly representable by both KV formats. Exercise
    // both sides of the single-tile fast path and a wrapped sliding window.
    for format in [KvFormat::Bf16, KvFormat::Fp32] {
        let g = Gpu::new(format)?;
        let b = Work::new(&g, 4120)?;
        for (d, pos) in [(256usize, 126usize), (128, 4095)] {
            let (rows, stride) = if d == 128 { (4096, 512) } else { (130, 1152) };
            let data: Vec<_> = (0..rows * stride)
                .map(|i| ((i * 13 + i / 43) % 61) as f32 / 32. - 1.)
                .collect();
            let cache = match format {
                KvFormat::Fp32 => g.metal.upload(&data)?,
                KvFormat::Bf16 => g.metal.upload(
                    &data
                        .iter()
                        .map(|x| (x.to_bits() >> 16) as u16)
                        .collect::<Vec<_>>(),
                )?,
            };
            let query: Vec<_> = (0..3 * 16 * d)
                .map(|i| ((i * 13 + i / 17) % 97) as f32 / 64. - 0.75)
                .collect();
            let gate: Vec<_> = (0..3 * 32 * d)
                .map(|i| (i % 31) as f32 / 16. - 1.)
                .collect();
            put(&b.query, 0, &query);
            put(&b.qkvz, 0, &gate);
            g.execute(3, |p| p.attend(&b, &cache, pos as u32, d as u32))?;
            let mut values = vec![0.; query.len()];
            get(&b.context, 0, &mut values);
            for row in 0..3 {
                for head in [0, 1, 5, 7, 8, 10, 15] {
                    let n = pos + row + 1;
                    let start = n.saturating_sub(2048);
                    let offset = (row * 16 + head) * d;
                    let mut out = vec![0f64; d];
                    let mut denom = 0.;
                    for t in start..n {
                        let base = (t % rows) * stride + (head / 8) * d;
                        let score = (0..d)
                            .map(|j| data[base + j] as f64 * query[offset + j] as f64)
                            .sum::<f64>();
                        let weight = (score / (d as f64).sqrt()).exp();
                        denom += weight;
                        for (j, v) in out.iter_mut().enumerate() {
                            *v += weight * data[base + 2 * d + j] as f64;
                        }
                    }
                    for (j, &value) in out.iter().enumerate() {
                        let scale = if d == 128 {
                            1.
                        } else {
                            1. / (1. + (-gate[offset * 2 + d + j] as f64).exp())
                        };
                        let expected = value * scale / denom;
                        assert!(
                            (values[offset + j] as f64 - expected).abs() < 1e-5,
                            "{format:?} d={d} {row} {head} {j}: {} vs {expected}",
                            values[offset + j]
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn index_matrix_respects_causal_and_branched_blocks() -> Result<()> {
    let g = Gpu::new(KvFormat::Fp32)?;
    let b = Work::new(&g, 2090)?;
    let (pos, n) = (2050, 13);
    let mut data = vec![0.; (pos + n) * 1152];
    for (row, kv) in data.chunks_mut(1152).enumerate() {
        for (j, k) in kv[1024..].iter_mut().enumerate() {
            *k = ((row * 17 + j * 31) % 97) as f32 - 48.;
        }
    }
    let cache = g.metal.upload(&data)?;
    let queries: Vec<_> = (0..n * 512)
        .map(|i| ((i * 17 + i / 7) % 67) as f32 - 33.)
        .collect();
    put(&b.value, 0, &queries);
    let parents = [0, 0, 0, 1, 2, 4, 3, 1];
    for (len, paths) in [
        (n, super::tree::Paths::default()),
        (8, super::tree::Paths::new(&parents)),
    ] {
        let blocks = (pos + len) / 4;
        put(&b.scratch, 0, &vec![f32::NAN; blocks * len]);
        g.execute_paths(len, &paths, super::Phase::Prefill, |p| {
            p.index(&b, &cache, pos as u32, blocks)
        })?;
        let mut scores = vec![0.; blocks * len];
        get(&b.scratch, 0, &mut scores);
        for row in 0..len {
            for block in 0..blocks {
                let last = 4 * block + 3;
                let got = scores[row * blocks + block];
                if last > pos + paths.depth(row) {
                    assert!(got.is_nan());
                    continue;
                }
                let mut idx = last;
                if last >= pos {
                    idx = row;
                    while paths.depth(idx) > last - pos {
                        idx = paths.parent(idx);
                    }
                    idx += pos;
                }
                let expected = (0..4)
                    .map(|h| {
                        let q = (row * 4 + h) * 128;
                        (0..128)
                            .map(|j| queries[q + j] * data[idx * 1152 + 1024 + j])
                            .sum::<f32>()
                            .max(0.)
                    })
                    .sum::<f32>();
                assert_eq!(got, expected, "{row} {block}");
            }
        }
    }
    Ok(())
}

#[test]
fn branched_sparse_attention_reads_only_the_selected_ancestors() -> Result<()> {
    let g = Gpu::new(KvFormat::Fp32)?;
    let b = Work::new(&g, 2060)?;
    let parents = [0, 0, 0, 1, 2, 4, 3, 1];
    let paths = super::tree::Paths::new(&parents);
    let mut kv = vec![0.; 2060 * 1152];
    // 2050 and 2051 close a partially committed block. Siblings 1 and 2
    // contribute different pooled keys and their successors have distinct tails.
    for i in 0..8 {
        let r = &mut kv[(2050 + i) * 1152..(2051 + i) * 1152];
        r[512..1024].fill((i + 1) as f32 * 4096.);
        r[1024 + 64 + i] = 1.;
    }
    let cache = g.metal.upload(&kv)?;
    let weights = g.metal.upload(&[1f32; 128])?;
    put(&b.query, 0, &[0.; 4096 * 8]);
    put(&b.qkvz, 0, &[0.; 8192 * 8]);
    let selected: Vec<_> = (1..=512)
        .map(f32::from_bits)
        .cycle()
        .take(8 * 512)
        .collect();
    put(&b.selected, 0, &selected);
    g.execute_paths(8, &paths, super::Phase::Decode, |p| {
        p.dispatch("index_pool", 8, 1, &[&cache, &weights], &[2050]);
        p.attend(&b, &cache, 2050, 256);
    })?;
    for i in [1, 2] {
        let mut key = [0.; 128];
        get(&cache, (2050 + i) * 1152 + 1024, &mut key);
        assert!(key[64] > 0. && key[64 + i] == key[64] && key[64 + 3 - i] == 0.);
    }
    for row in 0..8 {
        let mut v = [0.; 4096];
        get(&b.context, row * 4096, &mut v);
        let mut i = row;
        let mut sum = 0;
        loop {
            sum += i + 1;
            if i == 0 {
                break;
            }
            i = parents[i];
        }
        let count = if row == 0 {
            2051
        } else {
            2047 + paths.depth(row)
        };
        let expected = sum as f32 * 2048. / count as f32;
        assert!(
            v.iter().all(|&a| (a - expected).abs() < 1e-4),
            "row {row}: {} != {expected}",
            v[0]
        );
    }
    Ok(())
}

#[test]
fn sparse_attention_includes_live_tail_and_ignores_future_rows() -> Result<()> {
    let g = Gpu::new(KvFormat::Fp32)?;
    let b = Work::new(&g, 2060)?;
    let mut kv = vec![0.; 2060 * 1152];
    for (i, row) in kv.as_chunks_mut::<1152>().0.iter_mut().enumerate() {
        row[512..1024].fill(i as f32);
    }
    let cache = g.metal.upload(&kv)?;
    put(&b.query, 0, &[0.; 4096 * 3]);
    put(&b.qkvz, 0, &[0.; 8192 * 3]);
    // Omit block 0 and keep 1..=512 in each row. Zero queries produce
    // uniform attention, and the zero gate multiplies that mean by 1/2.
    let selected: Vec<_> = (1..=512)
        .map(f32::from_bits)
        .cycle()
        .take(3 * 512)
        .collect();
    put(&b.selected, 0, &selected);
    g.execute(3, |p| p.attend(&b, &cache, 2051, 256))?;
    let mut out = vec![0.; 3 * 4096];
    get(&b.context, 0, &mut out);
    for (i, row) in out.as_chunks::<4096>().0.iter().enumerate() {
        let mean = (4 + 2051 + i) as f32 / 4.;
        assert!(
            row.iter().all(|&v| (v - mean).abs() < 1e-3),
            "{} != {mean}",
            row[0]
        );
    }
    Ok(())
}

#[test]
fn bf16_inputs_use_two_byte_strides_and_fp32_accumulators() -> Result<()> {
    let g = Gpu::with_activations(KvFormat::Bf16, super::Activations::Bf16)?;
    let (n, cols) = (121, 512);
    let x: Vec<_> = (0..(n + 1) * cols)
        .map(|i| ((i * 53 + i / 7) % 115) as f32 / 64. - 0.875)
        .collect();
    let packed: Vec<_> = x.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let input = g.metal.upload(&packed)?;
    for (kind, rows) in [
        (Kind::Q8_0, 260),
        (Kind::Q8_0, 544),
        (Kind::BF16, 512),
        (Kind::Q6K, 96),
        (Kind::F32, 1),
    ] {
        let mut raw: Vec<u8> = (0..kind.stride(cols)? * rows)
            .map(|i| (i * 41 + i / 7) as u8)
            .collect();
        for block in raw.chunks_exact_mut(kind.block().1) {
            match kind {
                Kind::Q8_0 => block[1] = 0x10,
                Kind::BF16 => block[1] = 0x3b,
                Kind::F32 => block[3] = 0x3b,
                Kind::Q6K => block[209] = 0x04,
                _ => unreachable!(),
            }
        }
        let m = Matrix::new(&raw, kind, cols, rows)?;
        let w = g.linear(m, rows)?;
        let y = g.floats((n + 1) * rows)?;
        for (first, count, phase) in [
            (1, n, super::Phase::Prefill),
            (1, 8, super::Phase::Decode),
            (n - 2, 3, super::Phase::Decode),
        ] {
            put(&y, 0, &vec![f32::NAN; (n + 1) * rows]);
            g.execute_paths(count, &Default::default(), phase, |p| {
                p.rows(&w, &input, &y, first, count)
            })?;
            let mut out = vec![0.; (count + 1) * rows];
            get(&y, 0, &mut out);
            assert!(out[count * rows..].iter().all(|v| v.is_nan()));
            for t in [0, count - 1] {
                let mut cpu = vec![0.; rows];
                bq_ops::gemv(m, &x[(first + t) * cols..(first + t + 1) * cols], &mut cpu)?;
                for (&a, &b) in cpu.iter().zip(&out[t * rows..]) {
                    assert!(
                        (a - b).abs() < 1e-4 * (1. + a.abs()),
                        "{kind:?} {rows} {count}: {a} vs {b}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn sparse_index_queries_stay_fp32_with_bf16_projection_inputs() -> Result<()> {
    // The index scorer consumes float queries, even when the subsequent
    // attention output is packed as BF16 for the output projection.
    let n = 8;
    let paths = super::tree::Paths::new(&[0, 0, 0, 1, 2, 4, 3, 1]);
    let values: Vec<_> = (0..512 * n)
        .map(|i| ((i * 11 + i / 17) % 201) as f32 / 73. - 1.2)
        .collect();
    let mut reference = None;
    for act in [super::Activations::Fp32, super::Activations::Bf16] {
        let g = Gpu::with_activations(KvFormat::Bf16, act)?;
        let queries = g.metal.upload(&values)?;
        let norm = g.metal.upload(&[1f32; 128])?;
        let output = g.metal.upload(&vec![f32::NAN; n * 512])?;
        g.execute_paths(n, &paths, super::Phase::Decode, |p| {
            p.run("index_queries", 4, &[&queries, &norm, &output], &[3070]);
        })?;
        let mut result = vec![0.; n * 512];
        get(&output, 0, &mut result);
        assert!(result.iter().all(|v| v.is_finite()));
        if let Some(expected) = reference {
            assert_eq!(result, expected);
        }
        reference = Some(result);
    }
    Ok(())
}

#[test]
fn sparse_selection_reuses_scores_but_keeps_absolute_query_rows() -> Result<()> {
    let g = Gpu::new(KvFormat::Fp32)?;
    let (pos, n) = (2080, super::state::INDEX_ROWS + 7);
    let blocks = (pos + n) / 4;
    let b = Work::new(&g, pos + n)?;
    let mut data = vec![0.; (pos + n) * 1152];
    for i in 0..blocks {
        let offset = (4 * i + 3) * 1152 + 1024;
        data[offset] = (i + 1) as f32;
        data[offset + 1] = (blocks - i) as f32;
    }
    let kv = g.metal.upload(&data)?;
    let mut queries = vec![0.; n.next_multiple_of(8) * 512];
    // The last chunk uses the opposite ranking from the same local row in
    // the first chunk. Its last SIMD tile also contains an inactive row.
    for i in 0..n {
        queries[i * 512 + usize::from(i < super::state::INDEX_ROWS)] = 1.;
    }
    put(&b.value, 0, &queries);
    put(&b.selected, 0, &vec![f32::NAN; (n + 1) * 512]);
    g.execute_paths(n, &Default::default(), super::Phase::Prefill, |p| {
        p.index(&b, &kv, pos as u32, blocks)
    })?;
    let mut selected = vec![0.; (n + 1) * 512];
    get(&b.selected, 0, &mut selected);
    for (i, row) in selected[..n * 512].as_chunks::<512>().0.iter().enumerate() {
        let start = if i < super::state::INDEX_ROWS {
            0
        } else {
            (pos + i + 1) / 4 - 512
        };
        assert!(
            row.iter()
                .enumerate()
                .all(|(j, v)| v.to_bits() as usize == start + j),
            "row {i}"
        );
    }
    assert!(selected[n * 512..].iter().all(|v| v.is_nan()));
    Ok(())
}
