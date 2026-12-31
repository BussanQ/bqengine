use super::*;
use half::{bf16, f16};
use safetensors::tensor::{serialize, TensorView};

fn checkpoint(data: &[(&str, Dtype, &[usize], &[u8])]) -> Result<Checkpoint> {
    let dir = tempfile::tempdir()?;
    let mut tensors = Vec::new();
    for &(name, dtype, shape, bytes) in data {
        tensors.push((name, TensorView::new(dtype, shape.to_vec(), bytes)?));
    }
    fs::write(
        dir.path().join("weights.safetensors"),
        serialize(tensors, None)?,
    )?;
    Checkpoint::open(dir.path())
}

#[test]
fn mlx_affine_mixed_shards_and_partial_rows() -> Result<()> {
    let scales = [f16::ONE.to_bits(); 4];
    let b = [f16::from_f32(-2.).to_bits(); 4];
    let c = checkpoint(&[
        ("a.weight", Dtype::U32, &[2, 2, 8], &[0x43; 128]),
        (
            "a.scales",
            Dtype::F16,
            &[2, 2, 1],
            bytemuck::cast_slice(&scales),
        ),
        ("a.biases", Dtype::F16, &[2, 2, 1], bytemuck::cast_slice(&b)),
    ])?;
    let m = c.matrix("a", 64)?;
    assert_eq!(m.shape, [64, 2, 2]);
    assert_eq!(m.encoding, Encoding::Blocks(26));
    assert_eq!(m.slice(1, 2)?.floats(&c)?, [1., 2.].repeat(64));
    let shard = Material::join(vec![m.slice(0, 1)?, m.slice(2, 2)?], vec![64, 3])?;
    assert_eq!(shard.slice(0, 2)?.floats(&c)?, [1., 2.].repeat(64));
    assert!(shard.slice(2, 2).is_err());
    assert!(c.matrix("a", 96).is_err());
    Ok(())
}

#[test]
fn inkling_interleaved_gate_and_up() -> Result<()> {
    let pair: Vec<u16> = (0..8)
        .flat_map(|i| [bf16::from_f32(i as f32).to_bits(); 64])
        .collect();
    let c = checkpoint(&[(
        "bank.weight",
        Dtype::BF16,
        &[2, 4, 64],
        bytemuck::cast_slice(&pair),
    )])?;
    let [gate, up] = c.matrix("bank", 64)?.alternate()?;
    assert_eq!(gate.shape, [64, 2, 2]);
    assert_eq!(gate.slice(1, 2)?.floats(&c)?, [[2.; 64], [4.; 64]].concat());
    assert_eq!(up.slice(3, 1)?.floats(&c)?, vec![7.; 64]);
    Ok(())
}

#[test]
fn gptq_awq_and_row_packed_codes_agree() -> Result<()> {
    let mut awq = vec![];
    let mut gptq = vec![];
    let mut packed = vec![];
    for col in 0..64 {
        let word = [0, 2, 4, 6, 1, 3, 5, 7]
            .into_iter()
            .enumerate()
            .fold(0u32, |v, (i, k)| v | (((k + col) % 16) << (i * 4)));
        awq.push(word);
    }
    for j in 0..8 {
        for i in 0..8 {
            gptq.push((0..8).fold(0u32, |v, k| v | (((i + 8 * j + k) % 16) << (4 * k))));
            packed.push((0..8).fold(0u32, |v, k| v | (((j + 8 * i + k) % 16) << (4 * k))));
        }
    }
    let s = [f16::from_f32(0.75).to_bits(); 8];
    let c = checkpoint(&[
        (
            "a.qweight",
            Dtype::I32,
            &[64, 1],
            bytemuck::cast_slice(&awq),
        ),
        ("a.qzeros", Dtype::I32, &[1, 1], &[0x44; 4]),
        ("a.scales", Dtype::F16, &[1, 8], bytemuck::cast_slice(&s)),
        (
            "b.qweight",
            Dtype::I32,
            &[8, 8],
            bytemuck::cast_slice(&gptq),
        ),
        ("b.qzeros", Dtype::I32, &[1, 1], &[0x33; 4]),
        ("b.scales", Dtype::F16, &[1, 8], bytemuck::cast_slice(&s)),
        (
            "c.weight_packed",
            Dtype::I32,
            &[8, 8],
            bytemuck::cast_slice(&packed),
        ),
        ("c.weight_zero_point", Dtype::I32, &[1, 1], &[0x44; 4]),
        (
            "c.weight_scale",
            Dtype::F16,
            &[8, 1],
            bytemuck::cast_slice(&s),
        ),
    ])?;
    let expected: Vec<f32> = (0..8)
        .flat_map(|row| (0..64).map(move |col| (((col + row) % 16) as f32 - 4.) * 0.75))
        .collect();
    for key in ["a", "b", "c"] {
        assert_eq!(c.matrix(key, 64)?.floats(&c)?, expected);
    }
    Ok(())
}

#[test]
fn microscaling_and_fp8_scales_are_row_local() -> Result<()> {
    let c = checkpoint(&[
        ("mx.weight", Dtype::U32, &[2, 16], &[0x38; 128]),
        ("mx.scales", Dtype::U8, &[2, 2], &[127, 128, 129, 130]),
        ("nv.weight", Dtype::U32, &[1, 8], &[0x2a; 32]),
        ("nv.scales", Dtype::U8, &[1, 4], &[0x38; 4]),
        ("nv.global_scale", Dtype::F32, &[1], &1344f32.to_le_bytes()),
        ("fp.weight", Dtype::F8_E4M3, &[2, 128], &[0xb8; 256]),
        (
            "fp.weight_scale",
            Dtype::F32,
            &[2, 1],
            bytemuck::cast_slice(&[1f32, 3.]),
        ),
    ])?;
    assert_eq!(
        c.matrix("mx", 64)?.floats(&c)?,
        [[1.; 32], [2.; 32], [4.; 32], [8.; 32]].concat()
    );
    assert_eq!(c.matrix("nv", 64)?.floats(&c)?, [-0.5, 0.5].repeat(32));
    assert_eq!(
        c.matrix("fp", 128)?.floats(&c)?,
        [[-1.; 128], [-3.; 128]].concat()
    );
    Ok(())
}

fn oqh_checkpoint(code: &str, words: usize) -> Result<(Checkpoint, serde_json::Value)> {
    let name = "model.layers.3.self_attn.o_proj";
    let packed = vec![0u32; 128 * words];
    let scales = [1f32 / 128.; 128];
    let c = checkpoint(&[
        (
            &format!("{name}.tq_words"),
            Dtype::U32,
            &[128, words],
            bytemuck::cast_slice(&packed),
        ),
        (
            &format!("{name}.tq_rscale"),
            Dtype::F32,
            &[128],
            bytemuck::cast_slice(&scales),
        ),
        (&format!("{name}.tq_isign"), Dtype::U32, &[1, 8], &[0; 32]),
        (&format!("{name}.tq_osign"), Dtype::U32, &[1, 4], &[0; 16]),
    ])?;
    Ok((
        c,
        serde_json::json!({"omlx_oqh":{"version":2,"tensors":{(name):{"code":code}}}}),
    ))
}

#[test]
fn oqh_rejects_unlisted_codes_and_incomplete_groups() -> Result<()> {
    let shape = crate::descriptor::Layout::for_family(bq_core::Family::Qwen4);
    let (mut c, mut v) = oqh_checkpoint("t2", 16)?;
    assert!(c.check_trellis(&serde_json::json!({}), shape).is_err());
    c.check_trellis(&v, shape)?;
    v["omlx_oqh"]["tensors"]["model.layers.3.self_attn.o_proj"]["code"] = "t6".into();
    assert!(c.check_trellis(&v, shape).is_err());
    v["omlx_oqh"]["tensors"]["model.layers.3.self_attn.v_proj"] = serde_json::json!({"code":"t3"});
    assert!(trellis::manifest(&v, shape).is_err());
    Ok(())
}

#[test]
fn oqh_stripes_keep_each_four_tile_group_in_its_row() {
    let columns = 36 * 16;
    for code in [16, 20, 24, 28, 32, 40, 48] {
        let words = 2 * 36 * code;
        let src = (0..words as u32).collect::<Vec<_>>();
        let mut out = vec![0u32; words];
        trellis::reorder(
            bytemuck::cast_slice(&src),
            bytemuck::cast_slice_mut(&mut out),
            columns,
            code,
        );
        for row in 0..2 {
            let row_start = row * 36 * code;
            for (start, tiles) in [(0, 32), (32, 4)] {
                let base = row_start + start * code;
                for t in 0..tiles {
                    let first = base + t / 4 * (code * 4) + t % 4;
                    // Each tile draws exactly its own words from this stripe.
                    let mut tile = (0..code).map(|w| out[first + 4 * w]).collect::<Vec<_>>();
                    tile.sort_unstable();
                    let expected = (0..code)
                        .map(|w| (base + w / 4 * 4 * tiles + t * 4 + w % 4) as u32)
                        .collect::<Vec<_>>();
                    assert_eq!(tile, expected);
                    let fine = match code {
                        28 => 4,
                        32 => 4,
                        40 => 6,
                        48 => 8,
                        _ => 0,
                    };
                    // The first four words from all four 16-step parts
                    // precede the first part's remaining words.
                    let word = if fine == 0 { 0 } else { 16 + (fine - 4) };
                    let first_coarse = base + word / 4 * 4 * tiles + t * 4 + word % 4;
                    assert_eq!(out[first] as usize, first_coarse);
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires Metal 4"]
fn oqh_known_projection_on_metal() -> Result<()> {
    use crate::{
        gpu::Gpu,
        ops::{Epilogue, Linear},
        weights::{Block, Mode, Plan},
    };
    let shape = crate::descriptor::Layout::for_family(bq_core::Family::Qwen4);
    let gpu = Gpu::for_model(1 << 30, Some((shape, true)))?;
    let mut linear = Linear::new(&gpu, 256)?;
    linear.prepare_trellis(&gpu, 256)?;
    let mut inputs = vec![0u16; 96 * 256];
    for row in inputs.chunks_exact_mut(256) {
        row[0] = bf16::ONE.to_bits();
    }
    let x = gpu.upload(&inputs)?;
    let y = gpu.alloc(96 * 128 * 4)?;
    let small = 32347. / 256.;
    for (code, words, centre) in [
        ("t2", 16, small),
        ("t2p5", 20, small),
        ("t3", 24, small),
        ("t3p5", 28, 21.),
        ("t4", 32, 28.5),
        ("t5", 40, 114.5),
        ("t6", 48, 112.5),
    ] {
        let (mut c, v) = oqh_checkpoint(code, words)?;
        c.check_trellis(&v, shape)?;
        let material = c.matrix("model.layers.3.self_attn.o_proj", 256)?;
        c.catalog.insert("projection".into(), material);
        let src = Source::Safe(Box::new(c));
        let mut head = Block::default();
        head.add(
            "weight",
            Mode::Planes,
            src.tensor("projection", &[256, 128])?,
        )?;
        let model = Plan {
            rotation: None,
            head,
            layers: vec![],
        }
        .upload(&gpu, false)?;
        for n in [1, 8, 65] {
            gpu.run(|p| linear.one(p, n, &x, &model.head["weight"], &y, Epilogue::F32, false))?;
            // An input impulse rotates to 256 identical 1/16 values.
            // Constant code words project onto only the DC coefficient.
            let expected = -centre * 16. / 128f32.sqrt();
            let mut values = vec![f32::NAN; n * 128];
            y.read(&mut values);
            for row in values.chunks_exact(128) {
                ensure!(
                    (row[0] - expected).abs() < 0.002 && row[1..].iter().all(|v| v.abs() < 0.002),
                    "incorrect {code} projection with {n} rows: {}, expected {expected}",
                    row[0]
                );
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires Metal 4"]
fn oqh_expert_routes_on_metal() -> Result<()> {
    use crate::{
        gpu::Gpu,
        ops::{Linear, Moe},
        weights::{Layer, Mode, Weight},
    };
    const K: usize = 256;
    let mut shape = crate::descriptor::Layout::for_family(bq_core::Family::Qwen4);
    shape.hidden = K;
    shape.inner = K;
    shape.experts = 8;
    shape.top_k = 2;
    let gpu = Gpu::for_model(1 << 30, Some((shape, true)))?;
    let linear = Linear::new(&gpu, K)?;
    let moe = Moe::new(&gpu, shape, 32, true)?;
    let mut weights = HashMap::new();
    let mut addresses = vec![];
    for key in ["gate", "up", "down"] {
        for copies in [shape.experts, 1] {
            let rows = K * copies;
            let words = rows * K / 2;
            let signs = copies * K / 4;
            let raw = gpu.alloc(words + signs + rows * 4)?;
            let w = Weight {
                signs: None,
                update: None,
                cols: K,
                rows,
                format: 32,
                mode: Mode::Trellis,
                data: raw.view(0, words),
                second: raw.view(words, signs),
                meta: raw.at(words + signs),
            };
            w.meta.write(&vec![1f32 / 4096.; rows]);
            if copies == 1 {
                weights.insert(format!("ffn_{key}_shexp.weight"), w);
            } else {
                addresses.extend(w.planes().map(|b| b.address()));
                weights.insert(key.to_owned(), w);
            }
        }
    }
    weights.insert(
        "ffn_gate_inp.weight".into(),
        Weight::float(gpu.alloc(8 * K * 4)?, K, 8),
    );
    weights.insert(
        "ffn_gate_inp_shexp.weight".into(),
        Weight::float(gpu.alloc(K * 4)?, K, 1),
    );
    let l = Layer {
        weights,
        bank: None,
        low_bias: false,
        bias: None,
        scales: Some(gpu.upload(&[1f32; 24])?),
        addresses: Some(gpu.upload(&addresses)?),
    };
    let mut rows = vec![0u16; 32 * K];
    for row in rows.chunks_exact_mut(K) {
        row[0] = bf16::ONE.to_bits();
    }
    let x = gpu.upload(&rows)?;
    let y = gpu.alloc(32 * K * 2)?;
    let round = |v| bf16::from_f32(v).to_f32();
    let coeff = -28.5 * 16. * 128f32.sqrt() / 4096.;
    let gate = round(coeff);
    let intermediate = round(gate * gate / (1. + (-gate).exp()));
    // Two equal routed weights sum to one and the shared gate is sigmoid(0).
    let expected = round(round(coeff * intermediate) * 1.5);
    for n in [1, 32] {
        gpu.run(|p| {
            moe.experts(p, &linear, &l, n, &x, None)?;
            moe.combine(p, n, None, &y)
        })?;
        y.read(&mut rows[..n * K]);
        for (i, &bits) in rows[..n * K].iter().enumerate() {
            let actual = bf16::from_bits(bits).to_f32();
            let want = if i % 128 == 0 { expected } else { 0. };
            ensure!(
                (actual - want).abs() <= 0.005,
                "trellis expert {n} rows: {i} produced {actual}, expected {want}"
            );
        }
    }
    Ok(())
}
