use super::*;
use crate::text::{
    gpu::{self, Region},
    tree::Paths,
    KvFormat,
};

fn device() -> Result<Option<Gpu>> {
    let mut g = Gpu::for_model(KvFormat::Bf16, Activations::Bf16, true)?;
    if !g.supports_inkling_tiles() {
        eprintln!("Apple9 Metal 4 tiles unavailable");
        return Ok(None);
    }
    g.enable_inkling_tiles()?;
    Ok(Some(g))
}

fn bf(v: f32) -> u16 {
    let bits = v.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}
fn wide(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}

fn read(buf: &Buffer, len: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(len);
    Region {
        buffer: buf,
        offset: 0,
        len,
    }
    .append(&mut bytes);
    bytes
}

fn weights(kind: Kind, cols: usize, rows: usize) -> Result<Vec<u8>> {
    let mut raw: Vec<u8> = (0..kind.stride(cols)? * rows)
        .map(|i| (i * 73 + i / 29 + i / 83) as u8)
        .collect();
    for (i, b) in raw.chunks_exact_mut(kind.block().1).enumerate() {
        let at = match kind {
            Kind::Q6K => 208,
            Kind::Q4K | Kind::Q5K => {
                b[2..4].copy_from_slice(&0x105au16.to_le_bytes());
                0
            }
            Kind::NvFp4 => {
                b[..4].fill(0x18);
                continue;
            }
            _ => 0,
        };
        b[at..at + 2].copy_from_slice(&(0x1400 + (i % 1024) as u16).to_le_bytes());
    }
    Ok(raw)
}

#[test]
fn quantized_projections_match_independent_gguf_and_respect_row_bounds() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let (cols, rows) = (2304, 128);
    let input: Vec<_> = (0..81 * cols)
        .map(|i| bf(((i * 53 + i / 7) % 115) as f32 / 64. - 0.875))
        .collect();
    let x = g.metal.upload(&input)?;
    for kind in [
        Kind::Q8_0,
        Kind::Q4K,
        Kind::Q5K,
        Kind::Q6K,
        Kind::Iq3Xxs,
        Kind::Iq4Xs,
    ] {
        let raw = weights(kind, cols, rows)?;
        let m = Matrix::new(&raw, kind, cols, rows)?;
        let w = g.linear(m, rows)?;
        assert!(w.planes.is_some());
        let mut matrix = vec![0.; rows * cols];
        for (r, dst) in matrix.chunks_exact_mut(cols).enumerate() {
            bq_ops::decode_row(m, r, dst)?;
        }
        let mut previous = Vec::new();
        for (n, phase) in [
            (1, Phase::Decode),
            (3, Phase::Decode),
            (8, Phase::Decode),
            (31, Phase::Prefill),
            (79, Phase::Prefill),
        ] {
            let mut result = vec![f32::NAN; (n + 1) * rows];
            let y = g.metal.upload(&result)?;
            g.execute_paths(n, &Paths::default(), phase, |p| p.rows(&w, &x, &y, 1, n))?;
            gpu::get(&y, 0, &mut result);
            assert!(result[n * rows..].iter().all(|v| v.is_nan()));
            if phase == Phase::Decode {
                assert_eq!(&result[..previous.len()], &previous);
                previous = result[..n * rows].to_vec();
            }
            for t in [0, n - 1] {
                let values = &input[(t + 1) * cols..(t + 2) * cols];
                for (r, row) in matrix.chunks_exact(cols).enumerate() {
                    let (mut sum, mut l1) = (0.0f64, 0.0f64);
                    for (&a, &b) in values.iter().zip(row) {
                        let term = f64::from(wide(a)) * f64::from(b);
                        sum += term;
                        l1 += term.abs();
                    }
                    let value = f64::from(result[t * rows + r]);
                    let tolerance = if phase == Phase::Decode {
                        0.0001
                    } else {
                        0.0006
                    };
                    // Compare to the interval around the FP64 reference,
                    // rounded once where the epilogue writes BF16. The
                    // IQ4_XS vocabulary projection returns FP32 logits.
                    let round = |v: f64| {
                        if phase == Phase::Decode && kind == Kind::Iq4Xs {
                            v
                        } else {
                            f64::from(wide(bf(v as f32)))
                        }
                    };
                    let error = 0.00001 + tolerance * l1;
                    assert_eq!(round(value), value);
                    assert!(
                        (round(sum - error)..=round(sum + error)).contains(&value),
                        "{kind:?} n={n}, ({t}, {r}) GPU={value} CPU={sum} L1={l1}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn affine_draft_matches_reference_codes_and_rejects_nonfinite_weights() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let (cols, rows) = (256, 128);
    let groups = cols / 64;
    let mut raw = Vec::with_capacity(cols * rows * 2);
    let mut values = Vec::new();
    for i in 0..rows * cols {
        let v = ((i * 41 + i / 9) % 139) as f32 / 128.;
        let bits = bf(match (i / 64) % 7 {
            0 => v + 0.25,
            1 => -v - 0.375,
            2 => 0.,
            3 => 0.25,
            _ => v - 0.625,
        });
        raw.extend_from_slice(&bits.to_le_bytes());
        values.push(wide(bits));
    }
    let pack =
        |src: &[u8]| g.pack_inkling(Matrix::new(src, Kind::BF16, cols, rows)?, rows, None, true);
    let w = pack(&raw)?;
    let bytes = read(&w.data, rows * groups * 36);
    let meta = w.planes.unwrap().meta as usize;
    for (i, group) in values.as_chunks::<64>().0.iter().enumerate() {
        let row = i / groups;
        let tile = |n, block| (row / 64 * n + block) * 64 + row % 64;
        let min = group.iter().copied().fold(f32::INFINITY, f32::min);
        let max = group.iter().copied().fold(0., f32::max);
        let negative = min.abs() > max.abs();
        let mut step = ((max - min) / 15.).max(1e-7) * if negative { 1. } else { -1. };
        let mut edge = if negative { min } else { max };
        let q = (edge / step).round();
        if q != 0. {
            step = edge / q;
        } else {
            edge = 0.;
        }
        let start = meta + 4 * tile(groups, i % groups);
        for (j, v) in [step, edge].into_iter().enumerate() {
            assert_eq!(
                &bytes[start + 2 * j..start + 2 * j + 2],
                &bf(v).to_le_bytes(),
                "group {i} coefficient {j}"
            );
        }
        for (j, &v) in group.iter().enumerate() {
            let slot = 8 * ((j >> 2) & 3) + 4 * ((j >> 4) & 1) + (j & 3);
            let pos = 16 * tile(2 * groups, 2 * (i % groups) + j / 32) + 4 * (slot / 8);
            let word = u32::from_le_bytes(bytes[pos..pos + 4].try_into()?);
            let actual = (word >> ((slot & 1) * 16 + 4 * ((slot % 8) >> 1))) & 15;
            let expected = ((v - edge) / step).round().clamp(0., 15.) as u32;
            assert_eq!(actual, expected, "group {i} element {j}");
        }
    }
    for bits in [0x7f80u16, 0xff80, 0x7fc1] {
        raw[444..446].copy_from_slice(&bits.to_le_bytes());
        assert!(pack(&raw).is_err());
    }
    Ok(())
}

fn values(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 24) as f32 - 128.) / 128.
        })
        .collect()
}

fn bf_at(bytes: &[u8], i: usize) -> f32 {
    wide(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

#[test]
fn relative_attention_handles_siblings_ring_wrap_and_long_splits() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let b = Work::new(&g)?;
    let bias = g.metal.upload(&values(1024 * 16, 71))?;
    let table = g.relative_bias(bias.clone())?;
    let parents = [0, 0, 1, 1, 3, 2, 5, 6];
    let paths = Paths::new(&parents);
    let n = parents.len();
    let cols = 24 * 128;
    let fields = [
        (&b.q, cols),
        (&b.rel, 24 * 16),
        (&b.gate, cols),
        (&b.sink, 24),
    ];
    let inputs: Vec<_> = fields
        .iter()
        .enumerate()
        .map(|(i, (_, d))| values(n * d, i as u32 + 39))
        .collect();
    let reference = g.metal.allocate(n * cols * 2)?;
    for (origin, cap, global) in [
        (1usize, 32usize, false),
        (1278, 1536, false),
        (1301, 1536, false),
        (1533, 1536, false),
        (8192, 8224, true),
        (4094, 4128, true),
        (8191, 8224, true),
    ] {
        let original: Vec<_> = values(cap * 2048, 50).into_iter().map(bf).collect();
        let kv = g.metal.upload(&original)?;
        for ((buf, _), v) in fields.iter().zip(&inputs) {
            gpu::put(buf, 0, v);
        }
        g.execute_paths(n, &paths, Phase::Decode, |p| {
            p.relative(&b, &kv, &table, origin as u32, cap as u32, global);
            p.grid(
                "ink_attention",
                (24, n),
                4,
                &[&b.q, &kv, &b.rel, &bias, &b.sink, &b.gate, &reference],
                &[
                    origin as u32,
                    cap as u32,
                    if global { cap as u32 } else { 1024 },
                    n as u32,
                ],
            );
        })?;
        let actual = read(&b.context, n * cols * 2);
        let expected = read(&reference, n * cols * 2);
        for i in 0..n * cols {
            let (v, f) = (bf_at(&actual, i), bf_at(&expected, i));
            assert!(
                (v - f).abs() <= 0.0004 + 0.01 * f.abs(),
                "origin={origin} i={i}: {v} vs {f}"
            );
        }
        // Materialize the ancestors in natural order as a target-only
        // session would do. Each tree row must match its own chain exactly.
        for r in 0..n {
            let mut row = r;
            let depth = paths.depth(r);
            for d in (0..=depth).rev() {
                let src = ((origin + row) % cap) * 2048;
                let dst = ((origin + d) % cap) * 4096;
                let mut bytes = Vec::with_capacity(4096);
                for v in &original[src..src + 2048] {
                    bytes.extend(v.to_le_bytes());
                }
                Region {
                    buffer: &kv,
                    offset: dst,
                    len: 4096,
                }
                .import(&bytes);
                row = parents[row];
            }
            for ((buf, width), v) in fields.iter().zip(&inputs) {
                gpu::put(buf, 0, &v[r * width..(r + 1) * width]);
            }
            g.execute(1, |p| {
                p.relative(&b, &kv, &table, (origin + depth) as u32, cap as u32, global)
            })?;
            let one = read(&b.context, cols * 2);
            let part = &actual[r * cols * 2..(r + 1) * cols * 2];
            assert!(
                one == part,
                "origin={origin} row={r}, first differing byte {:?}",
                one.iter().zip(part).position(|(a, b)| a != b)
            );
        }
    }
    Ok(())
}

#[test]
fn prompt_attention_is_invariant_to_checkpoint_splits() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let b = Work::new(&g)?;
    let table = g.relative_bias(g.metal.upload(&values(1024 * 16, 105))?)?;
    let n = 43;
    let cols = 24 * 128;
    let inputs = [
        (&b.q, cols, values(n * cols, 11)),
        (&b.rel, 24 * 16, values(n * 24 * 16, 12)),
        (&b.gate, cols, values(n * cols, 13)),
        (&b.sink, 24, values(n * 24, 14)),
    ];
    let cap = 1152;
    let kv = g.metal.upload(
        &values(cap * 2048, 104)
            .into_iter()
            .map(bf)
            .collect::<Vec<_>>(),
    )?;
    // A partial query tile at the start and end, including a KV ring wrap.
    for (origin, global) in [(31, true), (1145, false)] {
        let part = |first: usize, end: usize| -> Result<Vec<u8>> {
            for (buf, width, v) in &inputs {
                gpu::put(buf, 0, &v[first * width..end * width]);
            }
            g.execute_paths(end - first, &Paths::default(), Phase::Prefill, |p| {
                p.relative(&b, &kv, &table, (origin + first) as u32, cap as u32, global);
            })?;
            Ok(read(&b.context, (end - first) * cols * 2))
        };
        let full = part(0, n)?;
        assert!(full.iter().any(|&v| v != 0));
        let split = [part(0, 1)?, part(1, 32)?, part(32, n)?].concat();
        assert!(full == split, "prompt attention changed at {origin}");
    }
    Ok(())
}

// Populate just the fifteen experts used by this routing pattern. Keep the
// real 128-expert stride and plane boundaries, including NVFP4 expansion.
fn stack(g: &Gpu, kind: Kind, cols: usize) -> Result<(Linear, Vec<u8>)> {
    let rows = 2304;
    let expert = weights(kind, cols, rows)?;
    let mut data = vec![0u8; 128 * expert.len()];
    for (i, row) in data.chunks_exact_mut(expert.len()).take(15).enumerate() {
        row.copy_from_slice(&expert);
        row.rotate_left(kind.stride(cols)? * i);
    }
    let m = Matrix::new(&data, kind, cols, 128 * rows)?;
    Ok((g.linear(m, rows)?, expert))
}

#[test]
fn chained_experts_match_single_row_and_scalar_projections() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let b = Work::new(&g)?;
    let input: Vec<_> = values(32 * 2304, 25).into_iter().map(bf).collect();
    let mut raw = Vec::new();
    for &x in &input {
        raw.extend(x.to_le_bytes());
    }
    let repeated = raw.repeat(32);
    Region {
        buffer: &b.norm[0],
        offset: 0,
        len: repeated.len(),
    }
    .import(&repeated);
    let ids: Vec<_> = (0..1024 * 8)
        .map(|i| f32::from_bits(i % 8 + (i / 8) % 8))
        .collect();
    gpu::put(&b.ids, 0, &ids);
    gpu::put(&b.weights, 0, &vec![0.125; 1024 * 8]);
    let scale = g.metal.upload(&[0.75f32; 128])?;
    for (up, down) in [
        (Kind::Iq1S, Kind::Q2_0),
        (Kind::Iq2Xxs, Kind::Q2_0),
        (Kind::Iq2S, Kind::Q2_0),
        (Kind::Iq2Xs, Kind::NvFp4),
    ] {
        let (a, gate_bytes) = stack(&g, up, 2304)?;
        let (d, down_bytes) = stack(&g, down, 1152)?;
        let run = |n, phase| -> Result<Vec<f32>> {
            gpu::put(&b.output, 0, &vec![f32::NAN; (n + 1) * 2304]);
            g.execute_paths(n, &Paths::default(), phase, |p| {
                p.packed_experts(&a, &d, &scale, &scale, &b);
                p.reduce_experts(&b);
            })?;
            let mut y = vec![0.; (n + 1) * 2304];
            gpu::get(&b.output, 0, &mut y);
            assert!(y[n * 2304..].iter().all(|v| v.is_nan()));
            y.truncate(n * 2304);
            assert!(y.iter().all(|v| v.is_finite()));
            Ok(y)
        };
        let one = run(1, Phase::Decode)?;
        let gate = read(&b.gated, 2 * 1152);
        let out = read(&b.expert_out, 2 * 2304);
        let dot = |m: Matrix<'_>, row: usize, x: &[u16]| -> Result<f32> {
            let mut w = vec![0.; x.len()];
            bq_ops::decode_row(m, row, &mut w)?;
            Ok(0.75 * w.iter().zip(x).map(|(&w, &v)| w * wide(v)).sum::<f32>())
        };
        let gu = Matrix::new(&gate_bytes, up, 2304, 2304)?;
        for r in (0..1152).step_by(17) {
            let gate_in = wide(bf(dot(gu, r, &input[..2304])?));
            let up_in = wide(bf(dot(gu, r + 1152, &input[..2304])?));
            let expected =
                4. * (gate_in / 4.).tanh() / (1. + (-gate_in).exp()) * (25. * (up_in / 25.).tanh());
            let value = bf_at(&gate, r);
            assert!(
                (value - expected).abs() < 0.02 * expected.abs() + 0.003,
                "{up:?} gate row {r}: {value} vs {expected}"
            );
        }
        let down_input: Vec<_> = (0..1152).map(|i| bf(bf_at(&gate, i))).collect();
        let dm = Matrix::new(&down_bytes, down, 1152, 2304)?;
        for r in (0..2304).step_by(17) {
            let expected = dot(dm, r, &down_input)?;
            let value = bf_at(&out, r);
            assert!(
                (value - expected).abs() < 0.006 * expected.abs() + 0.0001,
                "{down:?} row {r}: {value} vs {expected}"
            );
        }
        let eight = run(8, Phase::Decode)?;
        assert_eq!(one, &eight[..2304], "{up:?}/{down:?} verification width");
        let prompt = run(8, Phase::Prefill)?;
        assert_eq!(eight, prompt, "{up:?}/{down:?} staged vs column order");
        let long = run(32, Phase::Prefill)?;
        assert_eq!(
            prompt,
            &long[..prompt.len()],
            "{up:?}/{down:?} checkpoint split"
        );
        // 1024 routes through the most popular expert include full
        // 48-row tiles and a short tail. Grouping cannot affect logits.
        let wide = run(1024, Phase::Prefill)?;
        assert!(
            wide.chunks_exact(long.len()).all(|chunk| chunk == long),
            "{up:?}/{down:?} wide prompt changed the reduction"
        );
    }
    Ok(())
}

#[test]
fn exponential_race_matches_position_indexed_reference_on_siblings() -> Result<()> {
    use crate::text::{inkling::VOCAB, sampling::Sampling};
    let Some(g) = device()? else { return Ok(()) };
    let b = Work::new(&g)?;
    let sampling = Sampling {
        seed: 0xbac73d0a6985b8f3,
        temperature: 0.65,
    };
    let paths = Paths::new(&[0, 0, 0, 2]);
    let mut logits = values(VOCAB, 97);
    for v in logits.iter_mut() {
        *v *= 5.;
    }
    for row in 0..4 {
        gpu::put(&b.logits, row * VOCAB, &logits);
    }
    let draws = sampling.draws(511, 0, 4, &paths);
    g.execute_paths(4, &paths, Phase::Decode, |p| {
        p.rank_data(&b.logits, &b.rank, &b.top, 4, 1, VOCAB);
        draws.encode(p, &b);
    })?;
    let predictions = draws.read(&b)?;
    fn mix(mut v: u64) -> u64 {
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
        v ^ (v >> 31)
    }
    for (row, pred) in predictions.iter().enumerate() {
        let pos = 512 + paths.depth(row) as u64;
        let key = mix(sampling
            .seed
            .wrapping_add(pos.wrapping_mul(0x9e3779b97f4a7c15)));
        let expected = logits
            .iter()
            .enumerate()
            .map(|(id, &v)| {
                let bits = mix(key ^ (id as u64 + 1).wrapping_mul(0xd1b54a32d192ed03)) >> 32;
                let u = (bits as f64 + 0.5) / 4294967296.;
                let score = v as f64 / sampling.temperature as f64 - (-(-u).ln_1p()).ln();
                (id, score)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0;
        assert_eq!(pred.id as usize, expected);
        assert_eq!(pred.logit, logits[expected]);
    }
    assert_eq!(predictions[1].id, predictions[2].id);
    Ok(())
}

#[test]
fn prompt_convolution_preserves_residual_and_wrapping_history() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let b = Work::new(&g)?;
    let history = values(16 * 6656, 13);
    let taps = g.metal.upload(&values(4 * 2304, 37))?;
    // 16 and 2048 rows overwrite exactly the three entries the first
    // tile needs. 256 and 257 rows exercise both threadgroup layouts.
    for (pos, n, offset, replace) in [
        (0, 9, 2048, true),
        (1, 15, 4352, false),
        (2, 16, 2048, false),
        (15, 17, 4352, false),
        (16, 256, 2048, true),
        (31, 257, 2048, false),
        (8192, 2048, 4352, false),
    ] {
        let a = g.metal.upload(&history)?;
        let ring = g.metal.upload(&history)?;
        let base = values(n * 2304, 91);
        let expected = g.metal.upload(&base)?;
        gpu::put(&b.hidden, 0, &base);
        let mut input = values(n * 2304, 73);
        for v in &mut input {
            *v = wide(bf(*v));
        }
        gpu::put(&b.output, 0, &input);
        g.execute_paths(n, &Paths::default(), Phase::Prefill, |p| {
            p.run(
                "ink_convolve_residual",
                72,
                &[&b.output, &taps, &a, &expected],
                &[pos, n as u32, offset, replace as u32],
            );
            p.dispatch(
                "ink_save",
                72,
                3,
                &[&b.output, &a],
                &[pos, n as u32, 2304, offset],
            );
            p.prompt_residual(&b, &taps, &ring, pos, offset, replace);
        })?;
        let bytes = base.len() * 4;
        assert!(
            read(&expected, bytes) == read(&b.hidden, bytes),
            "residual {pos}/{n}"
        );
        let bytes = history.len() * 4;
        assert!(read(&a, bytes) == read(&ring, bytes), "ring {pos}/{n}");
    }
    Ok(())
}

#[test]
fn routed_residual_matches_separate_convolution_across_a_ring_seam() -> Result<()> {
    let Some(g) = device()? else { return Ok(()) };
    let b = Work::new(&g)?;
    let n = 8;
    let paths = Paths::new(&[0, 0, 0, 1, 3, 2, 5, 6]);
    let raw: Vec<_> = values(8 * n * 2304, 75)
        .into_iter()
        .flat_map(|x| bf(x).to_le_bytes())
        .collect();
    Region {
        buffer: &b.expert_out,
        offset: 0,
        len: raw.len(),
    }
    .import(&raw);
    let reverse: Vec<_> = (0..64).map(|i| f32::from_bits((i * 53) % 64)).collect();
    gpu::put(&g.ink_tiles.as_ref().unwrap().reverse, 0, &reverse);
    let weights: Vec<_> = values(8 * n, 88)
        .into_iter()
        .map(|x| 1. / (1. + (-x).exp()))
        .collect();
    gpu::put(&b.weights, 0, &weights);
    let base = values(n * 2304, 93);
    let history = values(16 * 6656, 44);
    let a = g.metal.upload(&history)?;
    let bcopy = g.metal.upload(&history)?;
    let past = g.metal.upload(&base)?;
    let taps = g.metal.upload(&values(4 * 2304, 7))?;
    gpu::put(&b.hidden, 0, &base);
    g.execute_paths(n, &paths, Phase::Decode, |p| {
        p.reduce_experts(&b);
        p.run(
            "ink_convolve_residual",
            72,
            &[&b.output, &taps, &a, &past],
            &[15, 8, 4352, 0],
        );
        p.reduce_convolution(&b, &taps, &bcopy, 15);
    })?;
    for (kind, expected, actual) in [
        (
            "ring",
            read(&a, history.len() * 4),
            read(&bcopy, history.len() * 4),
        ),
        (
            "residual",
            read(&past, base.len() * 4),
            read(&b.hidden, base.len() * 4),
        ),
    ] {
        let changed = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
        assert_eq!(changed, 0, "{kind} differing bytes");
    }
    Ok(())
}
