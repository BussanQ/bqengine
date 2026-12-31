// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 Qwen4Loop and Qwen4ExpTarget.
//! A repeated layer shares its projection weights with the base model,
//! while its state, position in the draft, and pass-specific gates differ.
use super::{copy_rows, Linear};
use crate::{
    abi::*,
    descriptor::LoopPlan,
    gpu::{Buf, Compute, Gpu},
    state::CHUNK,
    weights::{Source, Weight},
};
use anyhow::{ensure, Context, Result};
use std::{collections::HashSet, path::Path};

struct Loader<'a> {
    gpu: &'a Gpu,
    src: Source,
    names: HashSet<String>,
    h: usize,
    rank: usize,
}
impl Loader<'_> {
    fn values(&mut self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        self.names.insert(name.to_owned());
        self.src.tensor(name, dims)?.floats()
    }
    fn gate(&mut self, name: &str, norm: bool) -> Result<Buf> {
        let mut v = self.values(name, &[self.h, 4])?;
        if norm {
            for x in &mut v {
                *x += 1.;
            }
        }
        self.gpu.upload(&v)
    }
    fn projection(&mut self, name: &str, cols: usize, rows: usize) -> Result<Weight> {
        let values = self.values(name, &[rows, cols])?;
        let mut out = vec![0f32; cols * rows];
        for (i, x) in values.chunks_exact(rows).enumerate() {
            for (j, &v) in x.iter().enumerate() {
                out[j * cols + i] = v;
            }
        }
        Ok(Weight::float(self.gpu.upload(&out)?, cols, rows))
    }
    fn projectors(&mut self, stem: &str, norm: &str, entry: bool) -> Result<Projectors> {
        let width = 4 * self.h;
        Ok(Projectors {
            norm: self.gate(norm, true)?,
            down: self.projection(
                &format!("{stem}_a_t"),
                if entry { 2 * width } else { width },
                self.rank,
            )?,
            up: self.projection(&format!("{stem}_b_t"), self.rank, width)?,
        })
    }
}

struct Projectors {
    norm: Buf,
    down: Weight,
    up: Weight,
}
struct Pass {
    entry: [Buf; 2],
    mixers: Vec<[Buf; 2]>,
}

pub(super) struct Repeat {
    plan: LoopPlan,
    entry: Projectors,
    anchor_norm: Buf,
    mixers: Vec<Projectors>,
    passes: Vec<Pass>,
    anchor: Buf,
    exit: Buf,
    input: Buf,
    delta: Buf,
    h: usize,
}
impl Repeat {
    pub fn new(gpu: &Gpu, root: &Path, plan: &LoopPlan, h: usize) -> Result<Self> {
        let src = Source::adapter(&root.join("loop_adapter_mlx.safetensors"))?;
        let rank = *src
            .dims("workspace_entry.entry_a_t")?
            .first()
            .context("missing loop rank")?;
        ensure!(
            rank > 0 && rank % 8 == 0 && rank <= h / 8,
            "invalid loop rank"
        );
        let mut b = Loader {
            gpu,
            src,
            names: HashSet::new(),
            h,
            rank,
        };
        let entry = b.projectors(
            "workspace_entry.entry",
            "workspace_entry.norm_s.weight",
            true,
        )?;
        let anchor_norm = b.gate("workspace_entry.norm_a.weight", true)?;
        let mut mixers = Vec::new();
        for &layer in &plan.mixers {
            mixers.push(b.projectors(
                &format!("mixer.{layer}.mix"),
                &format!("mixer.{layer}.norm.weight"),
                false,
            )?);
        }
        let mut passes = Vec::new();
        for pass in 1..plan.passes {
            let name = format!("pass.{pass}.workspace_entry");
            let mut gates = Pass {
                entry: [
                    b.gate(&format!("{name}.gs_tanh"), false)?,
                    b.gate(&format!("{name}.gm_tanh"), false)?,
                ],
                mixers: vec![],
            };
            b.names.insert(format!("{name}.gm"));
            for &i in &plan.mixers {
                let name = format!("pass.{pass}.mixer.{i}");
                gates.mixers.push([
                    b.gate(&format!("{name}.one_plus_dkappa_tanh"), false)?,
                    b.gate(&format!("{name}.gamma_tanh"), false)?,
                ]);
                b.names.insert(format!("{name}.one_plus_dkappa"));
                b.names.insert(format!("{name}.gamma"));
            }
            passes.push(gates);
        }
        for key in b.src.names() {
            ensure!(b.names.contains(key), "unsupported loop tensor {key}");
        }
        let bytes = CHUNK * h * 4 * 4;
        Ok(Self {
            plan: plan.clone(),
            entry,
            anchor_norm,
            mixers,
            passes,
            anchor: gpu.alloc(bytes)?,
            exit: gpu.alloc(bytes)?,
            input: gpu.alloc(bytes)?,
            delta: gpu.alloc(bytes)?,
            h,
        })
    }
    pub fn weight(&self, i: usize) -> usize {
        self.plan.physical(i).0
    }
    pub fn reads(&self, i: usize) -> bool {
        let (layer, pass) = self.plan.physical(i);
        layer == self.plan.first || pass > 0 && self.plan.mixers.contains(&layer)
    }
    pub fn apply(
        &self,
        p: &mut Compute<'_>,
        linear: &Linear,
        h: &super::hyper::Hyper,
        n: usize,
        i: usize,
    ) -> Result<()> {
        let (layer, pass) = self.plan.physical(i);
        let width = (4 * self.h) as u32;
        if pass == 0 {
            if layer == self.plan.first {
                p.call(
                    "copy_rows_f32",
                    (n * width as usize).div_ceil(256),
                    256,
                    &[&h.streams, &self.anchor],
                    &RowCopyParams {
                        rows: n as u32,
                        width,
                        source_stride: width,
                        destination_stride: width,
                        ..Default::default()
                    },
                )?;
            }
            return Ok(());
        }
        let gates = &self.passes[pass - 1];
        let args = HyperConnectionParams {
            rows: n as u32,
            hidden: self.h as u32,
            streams: 4,
            rank: (self.h / 8) as u32,
            inject: 0,
        };
        let normalize = |p: &mut Compute<'_>, x: &Buf, norm: &Buf| {
            let bindings = [x, norm, norm, &h.norm, norm, norm, norm, norm, norm];
            if n > 64 {
                p.call(
                    format!("hyper_connection_norm_loaded_{}_f32", self.h).as_str(),
                    n,
                    512,
                    &bindings,
                    &args,
                )
            } else {
                p.call(
                    format!("hyper_connection_norm_streams1_{}_f32", self.h).as_str(),
                    (4, n),
                    256,
                    &bindings,
                    &args,
                )
            }
        };
        let project = |p: &mut Compute<'_>, x: &Buf, weights: &Projectors| -> Result<()> {
            linear.float(p, n, x, &weights.down, &h.low, weights.down.rows, 0, false)?;
            linear.float(
                p,
                n,
                &h.low,
                &weights.up,
                &self.delta,
                width as usize,
                0,
                true,
            )
        };
        if layer == self.plan.first {
            for (index, (src, norm)) in [
                (&h.streams, &self.entry.norm),
                (&self.anchor, &self.anchor_norm),
            ]
            .into_iter()
            .enumerate()
            {
                normalize(p, src, norm)?;
                copy_rows(
                    p,
                    &h.norm,
                    &self.input,
                    RowCopyParams {
                        rows: n as u32,
                        width,
                        source_stride: width,
                        destination_stride: 2 * width,
                        destination_column: index as u32 * width,
                        ..Default::default()
                    },
                )?;
            }
            project(p, &self.input, &self.entry)?;
            p.call(
                format!("loop_adapter_entry_{}_f32", self.h).as_str(),
                n,
                256,
                &[
                    &h.streams,
                    &self.exit,
                    &self.anchor,
                    &self.delta,
                    &self.entry.norm,
                    &gates.entry[0],
                    &gates.entry[1],
                ],
                &args,
            )?;
        }
        if let Ok(slot) = self.plan.mixers.binary_search(&layer) {
            let mixer = &self.mixers[slot];
            normalize(p, &self.exit, &mixer.norm)?;
            project(p, &h.norm, mixer)?;
            p.call(
                format!("loop_adapter_mixer_{}_f32", self.h).as_str(),
                n,
                256,
                &[
                    &h.streams,
                    &self.delta,
                    &gates.mixers[slot][0],
                    &gates.mixers[slot][1],
                ],
                &args,
            )?;
        }
        Ok(())
    }
}
