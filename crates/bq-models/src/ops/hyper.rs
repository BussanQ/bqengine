// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 HyperConnection and Qwen4ExpTarget.
//! The four FP32 residual streams persist across layers. Large prompt
//! chunks fold both branches into the following normalization. A verify
//! block uses one threadgroup per stream, folding one branch at a time.
use super::{Epilogue, Linear};
use crate::{
    abi::*,
    gpu::{Buf, Compute, Gpu},
    state::CHUNK,
    weights::Layer,
};
use anyhow::Result;

pub(super) struct Hyper {
    h: usize,
    pub streams: Buf,
    pub(super) norm: Buf,
    pub(super) low: Buf,
    gate: Buf,
    pub mixer: Buf,
    pub ffn: Buf,
    weights: Buf,
    ffn_weights: Buf,
    partials: Buf,
    counters: Buf,
}
#[derive(Clone, Copy)]
pub(super) enum Mix {
    Attention(usize),
    Ffn(usize),
    Output(bool),
}

impl Hyper {
    pub fn new(gpu: &Gpu, h: usize, mut scratch: super::Scratch<'_>) -> Result<Self> {
        let size = CHUNK * h * 2;
        Ok(Self {
            h,
            streams: gpu.alloc(size * 8)?,
            norm: scratch.alloc(size * 4)?,
            low: scratch.alloc(size / 8)?,
            gate: scratch.alloc(size * 4)?,
            mixer: gpu.alloc(size)?,
            ffn: gpu.alloc(size)?,
            weights: gpu.alloc(CHUNK * 16)?,
            ffn_weights: gpu.alloc(CHUNK * 16)?,
            partials: gpu.alloc(64 * 16 * 4)?,
            counters: gpu.alloc(64 * 4)?,
        })
    }
    fn params(&self, n: usize) -> HyperConnectionParams {
        HyperConnectionParams {
            rows: n as u32,
            hidden: self.h as u32,
            streams: 4,
            rank: (self.h / 8) as u32,
            inject: 0,
        }
    }
    pub fn init(&self, p: &mut Compute<'_>, n: usize, embedding: &Buf) -> Result<()> {
        p.call(
            "hyper_connection_init_f32",
            (n, self.h / 256),
            256,
            &[embedding, &self.streams],
            &self.params(n),
        )
    }
    pub fn combine(&self, p: &mut Compute<'_>, n: usize) -> Result<()> {
        p.call(
            "hyper_connection_combine_f32",
            (n, self.h / 256),
            256,
            &[&self.streams, &self.ffn, &self.ffn_weights],
            &self.params(n),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mix(
        &self,
        p: &mut Compute<'_>,
        linear: &Linear,
        l: &Layer,
        n: usize,
        mix: Mix,
        y: &Buf,
        table: bool,
    ) -> Result<()> {
        let wide = n > 64;
        let (input, down, up, inject, weights) = match mix {
            Mix::Attention(_) => (
                "hc_attn_norm.weight",
                "hc_attn_down.weight",
                "hc_attn_up.weight",
                "hc_attn_inject.weight",
                &self.weights,
            ),
            Mix::Ffn(_) => (
                "hc_ffn_norm.weight",
                "hc_ffn_down.weight",
                "hc_ffn_up.weight",
                "hc_ffn_inject.weight",
                &self.ffn_weights,
            ),
            Mix::Output(_) => (
                "output_hc_norm.weight",
                "output_hc_down.weight",
                "output_hc_up.weight",
                "",
                &self.weights,
            ),
        };
        let (norm, down, up) = (&l[input].data, &l[down], &l[up]);
        let projection = l.get(inject);
        let mut args = self.params(n);
        args.inject = projection.is_some() as u32;
        let mut bindings = [
            &self.streams,
            norm,
            projection.map_or(norm, |w| &w.data),
            &self.norm,
            weights,
            norm,
            norm,
            norm,
            norm,
        ];
        let action = match mix {
            Mix::Attention(0 | 1) | Mix::Output(false) => "",
            Mix::Ffn(i) => {
                bindings[5] = &self.mixer;
                bindings[6] = &self.weights;
                if wide && i != 0 {
                    "branch_"
                } else {
                    "combine_"
                }
            }
            _ if wide => {
                bindings[5..].copy_from_slice(&[
                    &self.mixer,
                    &self.weights,
                    &self.ffn,
                    &self.ffn_weights,
                ]);
                "combine2_"
            }
            _ => {
                bindings[5] = &self.ffn;
                bindings[6] = &self.ffn_weights;
                "combine_"
            }
        };
        let h = self.h;
        if wide {
            let name = format!("hyper_connection_{action}norm_loaded_{h}_f32");
            p.call(name.as_str(), n, 512, &bindings, &args)?;
        } else {
            let rows = if n <= linear.cores { 1 } else { 2 };
            let name = format!("hyper_connection_{action}norm_streams{rows}_{h}_f32");
            bindings[7] = &self.partials;
            bindings[8] = &self.counters;
            p.call(name.as_str(), (4, n.div_ceil(rows)), 256, &bindings, &args)?;
        }
        args.inject = 0;
        let prepared = linear.table_input(up, n);
        if n <= 2 && !down.is_float() {
            linear.one(p, n, &self.norm, down, &self.low, Epilogue::Low, false)?;
        } else {
            linear.mul(p, n, &self.norm, down, &self.low)?;
            if prepared {
                p.call(
                    "hyper_connection_low_table16",
                    n,
                    256,
                    &[&self.low, &linear.table, &linear.sums],
                    &args,
                )?;
            } else {
                p.call(
                    "hyper_connection_low",
                    (n * h / 8).div_ceil(256),
                    256,
                    &[&self.low],
                    &args,
                )?;
            }
        }
        if !table && (wide || n <= 2) && !up.is_float() {
            return linear.one(p, n, &self.low, up, y, Epilogue::Mix(&self.norm), false);
        }
        linear.one(p, n, &self.low, up, &self.gate, Epilogue::Plain, prepared)?;
        if table {
            p.call(
                "hyper_connection_mix_table16",
                (n, h / 256),
                256,
                &[&self.norm, &self.gate, y, &linear.table, &linear.sums],
                &args,
            )
        } else {
            p.call(
                "hyper_connection_mix",
                (n, h / 256),
                256,
                &[&self.norm, &self.gate, y],
                &args,
            )
        }
    }
}

impl Hyper {
    pub fn last(&self, p: &mut Compute<'_>, b: &crate::state::Batch<'_>) -> Result<()> {
        for (i, s) in b.seq.iter().enumerate() {
            let last = s.first + s.rows - 1;
            if last == i {
                continue;
            }
            for (buf, width) in [(&self.streams, self.h * 4), (&self.weights, 4)] {
                p.call(
                    "copy_rows_f32",
                    width.div_ceil(256),
                    256,
                    &[buf, buf],
                    &RowCopyParams {
                        rows: 1,
                        width: width as u32,
                        source_row: last as u32,
                        source_stride: width as u32,
                        destination_row: i as u32,
                        destination_stride: width as u32,
                        ..Default::default()
                    },
                )?;
            }
        }
        Ok(())
    }
}
