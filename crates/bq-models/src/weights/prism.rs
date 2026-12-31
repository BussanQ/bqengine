// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 GgufFile::readRotation and Qwen3_8.
//! Prism projects H(Dx) and stores its token rows in the inverse order,
//! D(Hr). The sign vectors apply to packed projections, never to ordinary
//! float projections in a mixed GDN input.
use super::{Layout, Mode, Plan, Source};
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};

const PREFIX: &str = "prism.hadamard.";
pub(crate) const BLOCK: usize = 1024;

pub(crate) struct Rotation(BTreeMap<usize, Vec<i8>>);

fn signs(widths: &[f64], values: &[f64]) -> Result<Rotation> {
    ensure!(!widths.is_empty(), "missing Prism sign widths");
    let mut signs = BTreeMap::new();
    let mut remaining = values;
    for &width in widths {
        ensure!(
            width > 0.
                && width.fract() == 0.
                && width <= remaining.len() as f64
                && (width as usize).is_multiple_of(BLOCK),
            "invalid Prism sign width"
        );
        let (v, tail) = remaining.split_at(width as usize);
        remaining = tail;
        ensure!(
            v.iter().all(|x| x.abs() == 1.),
            "Prism signs must be +1 or -1"
        );
        let data = v.iter().map(|&s| s as i8).collect();
        ensure!(
            signs.insert(width as usize, data).is_none(),
            "duplicate Prism sign width"
        );
    }
    ensure!(remaining.is_empty(), "excess Prism signs");
    Ok(Rotation(signs))
}

pub(super) fn parse(source: &Source, shape: Layout, plan: &Plan<'_>) -> Result<Option<Rotation>> {
    let Source::Gguf(m) = source else {
        return Ok(None);
    };
    let h = m.header();
    let mut present = false;
    for key in h.keys().filter_map(|k| k.strip_prefix(PREFIX)) {
        present = true;
        ensure!(
            matches!(
                key,
                "version"
                    | "block_size"
                    | "transform"
                    | "axis"
                    | "sign_mode"
                    | "gdn_v_grouped"
                    | "weight_names"
                    | "inverse_weight_names"
                    | "sign_widths"
                    | "sign_values"
            ),
            "unknown Prism field {key}"
        );
    }
    if !present {
        return Ok(None);
    }
    ensure!(
        shape.family == bq_core::Family::Qwen38,
        "unsupported target for Prism rotation"
    );
    ensure!(
        h.integer("prism.hadamard.version")? == 1
            && h.integer("prism.hadamard.block_size")? == BLOCK as u64
            && h.integer("prism.hadamard.gdn_v_grouped")? == 1
            && h.text("prism.hadamard.transform")? == "normalized-sylvester-walsh-hadamard"
            && h.text("prism.hadamard.axis")? == "input-last-dimension"
            && h.text("prism.hadamard.sign_mode")? == "explicit",
        "unsupported Prism transform"
    );
    let signs = signs(
        &h.numbers("prism.hadamard.sign_widths")?,
        &h.numbers("prism.hadamard.sign_values")?,
    )?;
    ensure!(
        h.strings("prism.hadamard.inverse_weight_names")? == ["token_embd.weight"]
            && m.tensor_span("token_embd.weight")?.0.ggml_type == 142,
        "Prism requires a PQ2_0 token table"
    );
    let named = h.strings("prism.hadamard.weight_names")?;
    let weights = named.iter().copied().collect::<BTreeSet<_>>();
    ensure!(
        !named.is_empty() && weights.len() == named.len(),
        "missing or duplicate Prism projection"
    );
    let mut planned = BTreeSet::new();
    for section in std::iter::once(&plan.head)
        .chain(&plan.layers)
        .flat_map(|block| block.0.values())
    {
        if !matches!(section.mode, Mode::Planes | Mode::Embedding) {
            continue;
        }
        ensure!(
            signs.0.contains_key(&section.cols),
            "missing Prism signs for width {}",
            section.cols
        );
        if section.mode == Mode::Planes {
            for part in &section.parts {
                planned.insert(part.origin.context("missing Prism tensor name")?.1);
            }
        }
    }
    ensure!(
        weights == planned,
        "Prism projection set does not match packed target tensors"
    );
    Ok(Some(signs))
}

#[cfg(target_os = "macos")]
impl Rotation {
    pub(crate) fn width(&self) -> usize {
        *self.0.keys().next_back().unwrap()
    }
    pub(super) fn attach(&self, gpu: &crate::gpu::Gpu, model: &mut super::Model) -> Result<()> {
        let mut signs = BTreeMap::new();
        for (&width, values) in &self.0 {
            signs.insert(width, gpu.upload(values)?);
        }
        for layer in std::iter::once(&mut model.head).chain(&mut model.layers) {
            for weight in layer.weights.values_mut() {
                if matches!(weight.mode, Mode::Planes | Mode::Embedding) {
                    weight.signs = Some(signs[&weight.cols].clone());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prism_signs_cover_whole_rotation_blocks() {
        let v = vec![-1.; BLOCK * 2];
        assert!(signs(&[1024.], &v[..BLOCK]).is_ok());
        assert!(signs(&[1024., 1024.], &v).is_err());
        assert!(signs(&[1024.], &v).is_err());
        assert!(signs(&[512.], &v[..512]).is_err());
        assert!(signs(&[2048.], &v[..BLOCK]).is_err());
        assert!(signs(&[1024.], &[0.; BLOCK]).is_err());
    }
}

#[cfg(test)]
mod fixture {
    use super::*;
    use crate::weights::Block;
    use bq_core::Family;
    fn string(data: &mut Vec<u8>, s: &str) {
        data.extend((s.len() as u64).to_le_bytes());
        data.extend(s.as_bytes());
    }
    fn header(data: &mut Vec<u8>, field: &str, ty: u32) {
        string(data, &format!("{PREFIX}{field}"));
        data.extend(ty.to_le_bytes());
    }
    fn array(data: &mut Vec<u8>, field: &str, ty: u32, n: u64) {
        header(data, field, 9);
        data.extend(ty.to_le_bytes());
        data.extend(n.to_le_bytes());
    }
    // PQ2_0 code 2 is +1. The first input sign is negative. Every
    // row is constant, so projection and inverse gather have closed forms.
    fn source(name: &str) -> Result<Source> {
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        data.extend(2u64.to_le_bytes());
        data.extend(10u64.to_le_bytes());
        for (field, value) in [
            ("version", 1u32),
            ("block_size", 1024),
            ("gdn_v_grouped", 1),
        ] {
            header(&mut data, field, 4);
            data.extend(value.to_le_bytes());
        }
        for (field, value) in [
            ("axis", "input-last-dimension"),
            ("transform", "normalized-sylvester-walsh-hadamard"),
            ("sign_mode", "explicit"),
        ] {
            header(&mut data, field, 8);
            string(&mut data, value);
        }
        for (key, s) in [
            ("weight_names", name),
            ("inverse_weight_names", "token_embd.weight"),
        ] {
            array(&mut data, key, 8, 1);
            string(&mut data, s);
        }
        array(&mut data, "sign_widths", 4, 1);
        data.extend(1024u32.to_le_bytes());
        array(&mut data, "sign_values", 1, 1024);
        data.push(255);
        data.resize(data.len() + 1023, 1);
        for (key, offset) in [("token_embd.weight", 0u64), ("output.weight", 64 * 8 * 34)] {
            string(&mut data, key);
            data.extend(2u32.to_le_bytes());
            data.extend(1024u64.to_le_bytes());
            data.extend(64u64.to_le_bytes());
            data.extend(142u32.to_le_bytes());
            data.extend(offset.to_le_bytes());
        }
        data.resize(data.len().next_multiple_of(32), 0);
        for _ in 0..2 * 64 * 8 {
            data.extend(0x3c00u16.to_le_bytes());
            data.extend([0xaa; 32]);
        }
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("prism.gguf"), data)?;
        Source::open(dir.path(), true)
    }
    fn plan(src: &Source) -> Result<Plan<'_>> {
        let mut head = Block::default();
        head.add(
            "embedding",
            Mode::Embedding,
            src.tensor("token_embd.weight", &[1024, 64])?,
        )?;
        head.add(
            "output.weight",
            Mode::Planes,
            src.tensor("output.weight", &[1024, 64])?,
        )?;
        let mut plan = Plan {
            head,
            layers: vec![],
            rotation: None,
        };
        plan.rotation = parse(src, Layout::for_family(Family::Qwen38), &plan)?;
        Ok(plan)
    }

    #[test]
    fn prism_manifest_matches_only_named_projections() -> Result<()> {
        let valid = source("output.weight")?;
        let model = plan(&valid)?;
        let signs = &model.rotation.as_ref().unwrap().0[&1024];
        assert_eq!(signs[0], -1);
        assert_eq!(signs[1023], 1);
        assert!(parse(&valid, Layout::for_family(Family::Qwen4), &model).is_err());
        assert!(plan(&source("token_embd.weight")?).is_err());
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires Metal 4"]
    fn prism_projection_and_inverse_gather() -> Result<()> {
        use crate::{
            gpu::Gpu,
            ops::{Epilogue, Linear},
        };
        use half::bf16;
        let gpu = Gpu::for_model(512 << 20, Some((Layout::for_family(Family::Qwen38), false)))?;
        let src = source("output.weight")?;
        let model = plan(&src)?.upload(&gpu, false)?;
        let mut lin = Linear::new(&gpu, 1024)?;
        lin.prepare_rotation(&gpu, 1024)?;
        let mut input = vec![0u16; 256 * 1024];
        for row in input.chunks_exact_mut(1024) {
            row[0] = bf16::ONE.to_bits();
        }
        let x = gpu.upload(&input)?;
        let y = gpu.alloc(256 * 64 * 4)?;
        for n in [1, 8, 256] {
            gpu.run(|p| {
                lin.one(
                    p,
                    n,
                    &x,
                    &model.head["output.weight"],
                    &y,
                    Epilogue::F32,
                    false,
                )
            })?;
            let mut values = vec![0f32; n * 64];
            y.read(&mut values);
            ensure!(
                values.iter().all(|&v| (v + 32.).abs() < 0.002),
                "incorrect rotated projection, rows={n}, first={}",
                values[0]
            );
        }
        let token = gpu.upload(&[17u32])?;
        gpu.run(|p| Linear::embed(p, &model.head["embedding"], &token, &y, 1))?;
        let mut values = [0u16; 1024];
        y.read(&mut values);
        assert_eq!(bf16::from_bits(values[0]).to_f32(), -32.);
        assert!(values[1..]
            .iter()
            .all(|&v| bf16::from_bits(v).to_f32() == 0.));
        Ok(())
    }
}
