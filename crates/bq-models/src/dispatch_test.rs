//! Compile and encode representative pipelines without executing any
//! command. Only real-weight integration tests check numerical results.
use crate::{
    descriptor::{Descriptor, DraftLayout, Layout},
    gpu::Gpu,
    ops::{self, Hybrid, Qwen, Work},
    state::*,
    weights::{self, Source},
};
use anyhow::{Context, Result};
use bq_core::Family::{self, *};

#[test]
#[ignore = "requires a Metal 4 GPU"]
fn encode_model_kernels() -> Result<()> {
    let mut errors = Vec::new();
    for family in [
        Nemo, Muse, Flint, Qwen38, Qwen36Moe, Qwen35Moe, FlashNext, Qwen4, Inkling,
    ] {
        let gpu = Gpu::for_model(4 << 30, Some((Layout::for_family(family), false)))?;
        if let Err(e) = encode(&gpu, family) {
            errors.push(format!("{}: {e:#}", family.name()));
        }
    }
    anyhow::ensure!(errors.is_empty(), "{}", errors.join("\n"));
    Ok(())
}

fn check_draft_history(gpu: &Gpu, state: &State) -> Result<()> {
    let size = state.geom.draft_window;
    let width = state.geom.model.hidden;
    let data: Vec<u8> = (0..size).map(|i| (i % 251 + 1) as u8).collect();
    state.window.write(&data);
    let saved = gpu.alloc(size)?;
    for (pos, at) in [(96, 128), (2067, 2112), (4011, 4096), (8192, 10240)] {
        saved.clear();
        state.save_history(&saved, pos, at);
        let mut expected = vec![0u8; size];
        for row in at.saturating_sub(WINDOW)..pos {
            for (base, stride) in [(0, width / 2), (WINDOW * width / 2, width / 16)] {
                let start = base + (row % WINDOW) * stride;
                expected[start..start + stride].copy_from_slice(&data[start..start + stride]);
            }
        }
        let mut actual = vec![0u8; size];
        saved.read(&mut actual);
        anyhow::ensure!(actual == expected, "draft ring mismatch from {pos} to {at}");
    }
    Ok(())
}

fn encode(gpu: &Gpu, family: Family) -> Result<()> {
    let mut shape = Layout::for_family(family);
    if family != Inkling {
        shape.layers = 4;
    }
    let d = Descriptor {
        shape,
        repeat: None,
        trellis: false,
        draft: DraftLayout {
            layers: 1,
            inner: 1024,
            query: 16,
            kv: 2,
            theta: 10000.,
            causal: false,
            taps: vec![0, 2],
            mask: 0,
            block: 8,
            epsilon: 1e-6,
        },
        info: Default::default(),
        target: String::new(),
        vision: String::new(),
    };
    let src = Source::Shapes([shape.hidden / 16, 16]);
    let plan = weights::target(&src, shape)?;
    let model = weights::shapes(plan, &gpu.alloc(16 << 20)?);
    let storage = Storage::new(gpu)?;
    let w = Work::new(gpu, &d, 1)?;
    for kv in [1, 2, 3, 4] {
        if kv == 3 && family != Qwen4 || kv == 4 && family != Muse {
            continue;
        }
        let g = Geometry::new(&d, kv, kv == 1)?;
        let state = State::new(gpu, g, 16384)?;
        if matches!(family, Inkling | Qwen4) && kv == 1 {
            check_draft_history(gpu, &state)?;
        }
        let ink = (family == Inkling)
            .then(|| ops::Inkling::new(gpu, 1, &w))
            .transpose()?;
        let nemo = (family == Nemo)
            .then(|| ops::Nemo::new(gpu, &model, 1))
            .transpose()?;
        let muse = (family == Muse)
            .then(|| ops::Muse::new(gpu, shape, 1, &model.head))
            .transpose()?;
        let qwen = shape
            .hyper()
            .then(|| {
                Qwen::new(
                    gpu,
                    g,
                    Source::Shapes([shape.hidden / 16, 16]),
                    1,
                    16384,
                    0,
                    &w,
                )
            })
            .transpose()?;
        let hybrid = matches!(family, Qwen38 | Qwen36Moe | Qwen35Moe | Flint)
            .then(|| Hybrid::new(gpu, g, 1))
            .transpose()?;
        for (decode, pos, n) in [
            (false, 0, 512),
            (false, 2560, 32),
            (false, 8192, 1),
            (true, 32, 2),
            (true, 8192, 8),
            (true, 2048, 16),
        ] {
            let b = storage.batch(
                vec![Sequence {
                    state: &state,
                    pos,
                    rotary: pos,
                    first: 0,
                    rows: n,
                    capture: None,
                }],
                decode,
                n,
                n,
            );
            let _unsubmitted = gpu
                .encode(|p| {
                    if decode {
                        w.rope.tree(p, &b)?;
                    } else {
                        w.rope.prefill(p, &b, None)?;
                    }
                    if let Some(t) = &nemo {
                        t.forward(p, &w, &model, &b, None)?;
                    }
                    if let Some(t) = &muse {
                        t.forward(p, &w, &model, &b, None)?;
                    }
                    if let Some(t) = &hybrid {
                        t.forward(p, &w, &model, &b, None)?;
                    }
                    if let Some(t) = &qwen {
                        t.forward(p, &w, &model, &b, None)?;
                    }
                    if let Some(t) = &ink {
                        t.forward(p, &w, &model, &b, None)?;
                    }
                    if decode {
                        w.project_head(p, &model.head, n, &w.final_rows)?;
                        b.commit_kv(p)?;
                        if let Some(t) = &qwen {
                            t.commit(p, &b)?;
                        }
                        if let Some(t) = &ink {
                            t.commit(p, &b)?;
                        }
                    }
                    Ok(())
                })
                .with_context(|| format!("KV {kv}, decode={decode}, pos={pos}, rows={n}"))?;
        }
    }
    Ok(())
}

/// This exercises the ABI, function constants and grid on any Metal 4
/// compiler. Do not submit quad-lane matmuls to a pair-lane GPU.
#[test]
#[ignore = "requires a Metal 4 GPU"]
fn encode_quad_input_tiles() -> Result<()> {
    let mut gpu = Gpu::new(4 << 30)?;
    gpu.apple10 = true;
    let buf = gpu.alloc(16 << 20)?;
    for apple11 in [false, true] {
        gpu.apple11 = apple11;
        let mut linear = ops::Linear::new(&gpu, 4096)?;
        linear.configure(&gpu, Qwen4, 3)?;
        let _cmd = gpu.encode(|p| {
            for format in [0, 6, 10, 26, 29, 35, 37] {
                let w = weights::Weight {
                    signs: None,
                    update: None,
                    rows: 4096,
                    cols: 2048,
                    mode: weights::Mode::Planes,
                    format,
                    data: buf.clone(),
                    second: buf.clone(),
                    meta: buf.clone(),
                };
                for n in [8, 24, 48, 512] {
                    linear
                        .target(n < 64, || linear.mul(p, n, &buf, &w, &buf))
                        .with_context(|| format!("format={format}, rows={n}, apple11={apple11}"))?;
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}
