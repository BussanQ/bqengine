// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 DenseLinear, DenseAttention and Normalization.
use crate::{
    abi::*,
    gpu::{Buf, Compute, Gpu},
};
use anyhow::{ensure, Result};

pub(super) struct Dense<T = Buf> {
    pub cols: usize,
    pub rows: usize,
    pub weights: T,
    pub bias: T,
    pub scale: Option<T>,
}
pub(super) struct Norm<T = Buf> {
    pub weights: T,
    pub bias: T,
}
impl Norm {
    pub fn layer(
        &self,
        p: &mut Compute<'_>,
        rows: usize,
        input: &Buf,
        out: &Buf,
        epsilon: f32,
        f32_output: bool,
    ) -> Result<()> {
        let name = if f32_output {
            "norm_layer_f32"
        } else {
            "norm_layer"
        };
        p.call(
            name,
            rows,
            256,
            &[input, &self.weights, &self.bias, out],
            &LayerNormParams {
                width: (self.weights.len / 2) as u32,
                epsilon,
            },
        )
    }
}

#[derive(Clone, Copy)]
pub(super) struct DevicePlan {
    pub cores: usize,
    pub quads: bool,
}
impl DevicePlan {
    pub fn new(gpu: &Gpu) -> Self {
        Self {
            cores: gpu.cores,
            quads: gpu.apple10,
        }
    }
    pub fn linear(
        self,
        p: &mut Compute<'_>,
        n: usize,
        input: &Buf,
        m: &Dense,
        y: &Buf,
        ep: &str,
    ) -> Result<()> {
        let half = 2 * n.div_ceil(64) * (m.rows / 64);
        let simd = if self.quads && half >= 12 * self.cores {
            2
        } else if n <= 64 || (self.quads && half < 8 * self.cores) {
            8
        } else {
            4
        };
        let suffix = if m.scale.is_some() {
            "_scaled_residual"
        } else {
            ep
        };
        let name = format!("dense_linear_m64n64s{simd}{suffix}");
        let args = DenseLinearParams {
            rows: n as u32,
            input_size: m.cols as u32,
            output_size: m.rows as u32,
            padding: 0,
        };
        ensure!(
            input.len >= n.next_multiple_of(64) * m.cols * 2
                && m.rows % 64 == 0
                && y.len >= n * m.rows * if suffix.ends_with("residual") { 4 } else { 2 },
            "invalid vision projection {}x{} at {n} rows",
            m.rows,
            m.cols
        );
        let bindings = [
            input,
            &m.weights,
            &m.bias,
            y,
            m.scale.as_ref().unwrap_or(&m.bias),
        ];
        p.call(
            name.as_str(),
            (n.div_ceil(64), m.rows / 64),
            32 * simd,
            &bindings[..4 + usize::from(m.scale.is_some())],
            &args,
        )
    }

    pub fn attention(
        self,
        p: &mut Compute<'_>,
        n: usize,
        heads: usize,
        dim: usize,
        tensors: [&Buf; 4],
    ) -> Result<()> {
        let padded = n.next_multiple_of(128);
        let q = dim.next_multiple_of(16);
        let args = DenseAttentionParams {
            rows: n as u32,
            scale: 1. / (dim as f32).sqrt(),
            query_head_stride: (padded * q) as u32,
            key_head_stride: (padded * q) as u32,
            value_head_stride: (padded * dim) as u32,
            output_head_stride: dim as u32,
            query_row_stride: q as u32,
            key_row_stride: q as u32,
            value_row_stride: dim as u32,
            output_row_stride: (heads * dim) as u32,
        };
        self.run(p, heads, dim, tensors, args)
    }

    pub fn interleaved(
        self,
        p: &mut Compute<'_>,
        n: usize,
        dim: usize,
        parts: usize,
        tensors: [&Buf; 4],
    ) -> Result<()> {
        let h = (dim * 16) as u32;
        let stride = parts as u32 * h;
        let args = DenseAttentionParams {
            rows: n as u32,
            scale: 1. / (dim as f32).sqrt(),
            query_head_stride: dim as u32,
            key_head_stride: dim as u32,
            value_head_stride: dim as u32,
            output_head_stride: dim as u32,
            query_row_stride: stride,
            key_row_stride: stride,
            value_row_stride: if parts == 2 { h } else { stride },
            output_row_stride: h,
        };
        self.run(p, 16, dim, tensors, args)
    }
    fn run(
        self,
        p: &mut Compute<'_>,
        heads: usize,
        dim: usize,
        tensors: [&Buf; 4],
        args: DenseAttentionParams,
    ) -> Result<()> {
        let n = args.rows as usize;
        let strides = [
            args.query_head_stride,
            args.key_head_stride,
            args.value_head_stride,
            args.output_head_stride,
        ]
        .map(|n| n as usize);
        let name = if self.quads {
            format!("dense_attention_lanes_{dim}")
        } else {
            format!("dense_attention_{dim}")
        };
        let groups = n.div_ceil(if self.quads { 64 } else { 32 });
        let threads = if !self.quads && dim > 96 { 256 } else { 128 };
        let run = if self.quads {
            1usize << (20 * self.cores / groups).clamp(1, heads).ilog2()
        } else {
            heads
        };
        for first in (0..heads).step_by(run) {
            let views: [Buf; 4] = std::array::from_fn(|i| tensors[i].at(first * strides[i] * 2));
            p.call(
                name.as_str(),
                (groups, run.min(heads - first)),
                threads,
                &views.each_ref(),
                &args,
            )?;
        }
        Ok(())
    }
}
