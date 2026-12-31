// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 ops/Lora.
use super::{Epilogue, Linear};
use crate::{
    abi::*,
    descriptor::Layout,
    gpu::{Buf, Compute, Gpu},
    state::CHUNK,
    weights::{adapter, Weight},
};
use anyhow::{ensure, Context, Result};

pub(super) struct Scratch {
    t: Buf,
    sums: Buf,
    shared: Option<[Buf; 3]>,
}

impl Linear {
    pub fn adapter(&mut self, gpu: &Gpu, plan: &adapter::Scratch, s: Layout) -> Result<()> {
        if plan.rank == 0 {
            return Ok(());
        }
        let shared = if plan.shared {
            Some([
                gpu.alloc(CHUNK * s.inner * 2)?,
                gpu.alloc(CHUNK * s.inner * 2)?,
                gpu.alloc(CHUNK * s.hidden * 2)?,
            ])
        } else {
            None
        };
        self.adapter = Some(Scratch {
            t: gpu.alloc(CHUNK * plan.rank * 2)?,
            sums: gpu.alloc((CHUNK * plan.stride * 4).max(4))?,
            shared,
        });
        Ok(())
    }

    /// Accumulate the base result and B(Ax) in FP32. The residual or
    /// activation is applied once, immediately before the final rounding.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn adapted(
        &self,
        p: &mut Compute<'_>,
        n: usize,
        x: &Buf,
        weights: &[(&Weight, usize)],
        y: &Buf,
        stride: usize,
        ep: Epilogue<'_>,
        prepared: bool,
    ) -> Result<()> {
        ensure!(
            matches!(
                ep,
                Epilogue::F32 | Epilogue::Plain | Epilogue::Gate(_) | Epilogue::Residual(_)
            ),
            "invalid LoRA epilogue"
        );
        let scratch = self.adapter.as_ref().unwrap();
        let fp32 = matches!(ep, Epilogue::F32);
        let sums = if fp32 { y } else { &scratch.sums };
        ensure!(sums.len >= n * stride * 4, "insufficient LoRA workspace");
        self.base(p, n, x, weights, sums, stride, Epilogue::F32, prepared)?;
        let t = &scratch.t;
        for &(w, at) in weights {
            let mut params = LoraTileParams {
                rows: n as u32,
                row_stride: stride as u32,
                cols: [w.rows as u32, 0, 0],
                column: at as u32,
                ..Default::default()
            };
            let b = if let Some(update) = w.update.as_ref() {
                let rank = update.rank as u32;
                let args = GgufFloatParams {
                    rows: n as u32,
                    input_size: w.cols as u32,
                    output_size: [rank, 0],
                    out_stride: [rank, rank],
                    ..Default::default()
                };
                let (kernel, rows, threads) = if n <= 128 && self.decoding.get() {
                    ("gguf_float_few_bf16_bf16", 8, 1024)
                } else {
                    ("gguf_float_bf16_bf16", 32, 256)
                };
                p.call(
                    kernel,
                    (update.rank / 8, n.div_ceil(rows)),
                    threads,
                    &[x, &update.a, t, &update.a, t],
                    &args,
                )?;
                params.lora = GgufLora {
                    rank,
                    t_stride: rank,
                    flags: 1,
                    ..Default::default()
                };
                &update.b
            } else if fp32 {
                continue;
            } else {
                t
            };
            p.call(
                format!("lora_tile_{}", ep.suffix()).as_str(),
                (w.rows.div_ceil(32), n.div_ceil(32)),
                32,
                &[sums, t, b, b, b, ep.aux(sums), y],
                &params,
            )?;
        }
        Ok(())
    }

    /// A shared expert runs in the normal route group. Replace only its
    /// rows before the router combines them with the selected experts.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn replace_shared(
        &self,
        p: &mut Compute<'_>,
        n: usize,
        x: &Buf,
        weights: [&Weight; 3],
        routes: &Buf,
        grouped: &Buf,
        params: &MoeCombineParams,
    ) -> Result<()> {
        let [gate, up, down] = weights;
        let [g, u, y] = self
            .adapter
            .as_ref()
            .and_then(|a| a.shared.as_ref())
            .context("missing LoRA shared workspace")?;
        self.mul(p, n, x, gate, g)?;
        self.one(p, n, x, up, u, Epilogue::Gate(g), false)?;
        self.mul(p, n, u, down, y)?;
        p.call(
            "lora_shared_output",
            (down.rows / 256, n),
            32,
            &[y, routes, grouped],
            params,
        )
    }
}
