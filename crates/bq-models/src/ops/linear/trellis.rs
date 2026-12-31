// SPDX-License-Identifier: Apache-2.0
// Derived from Splash 1.9.3 LinearGguf and Trellis.
use super::{Epilogue, Linear, Segment};
use crate::{
    abi::{GgufTrellisParams, TrellisRotationParams},
    gpu::{Buf, Compute, Gpu, Kernel},
    state::CHUNK,
};
use anyhow::{ensure, Context, Result};

pub(crate) fn rotation(k: usize) -> usize {
    (1usize << k.trailing_zeros()).min(4096)
}
impl Linear {
    pub fn prepare_trellis(&mut self, gpu: &Gpu, cols: usize) -> Result<()> {
        // FP32 index projections also consume the low half of each
        // rotated input. One extra float per block holds its sum.
        self.rotated = Some(gpu.alloc(CHUNK * (cols * 4 + cols / 64 * 4))?);
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn trellis(
        &self,
        p: &mut Compute<'_>,
        n: usize,
        x: &Buf,
        part: Segment<'_>,
        y: &Buf,
        stride: usize,
        ep: Epilogue<'_>,
    ) -> Result<()> {
        let w = part.w;
        let k = w.cols;
        let block = rotation(k);
        ensure!(
            matches!(ep, Epilogue::Plain | Epilogue::Residual(_) | Epilogue::F32)
                && part.offset % 128 == 0
                && w.rows % 128 == 0
                && block >= 64,
            "invalid trellis projection"
        );
        let prefill = n > 64;
        let wide = matches!(ep, Epilogue::F32);
        let storage = n.next_multiple_of(if prefill { 32 } else { 16 });
        let low = if wide { storage * k * 2 } else { 0 };
        let sums = storage * k * 2 + low;
        let rot = self
            .rotated
            .as_ref()
            .context("missing rotated input workspace")?;
        ensure!(
            sums + storage * (k / block) * 4 <= rot.len,
            "rotated projection exceeds scratch"
        );
        let name = format!(
            "gguf_rotate_bits_{}b{block}",
            if wide { "f32_" } else { "" }
        );
        p.call(
            name.as_str(),
            (k / block, n),
            (block / 2).min(256),
            &[x, &w.second, rot],
            &TrellisRotationParams {
                width: k as u32,
                sums_offset: sums as u32,
                low_offset: low as u32,
            },
        )?;
        let params = GgufTrellisParams {
            rows: n as u32,
            input_size: k as u32,
            out_stride: stride as u32,
            cols: [w.rows as u32, 0, 0],
            code: [w.format, 0, 0],
            offset: [part.offset as u32, 0, 0],
            splits: 1,
            block: block as u32,
            sums_offset: sums as u32,
            low_offset: low as u32,
        };
        let [a, b, c] = w.planes();
        let buffers = [rot, a, b, c, a, b, c, a, b, c, y, ep.aux(x), y, y];
        let suffix = ep.suffix();
        let codes = [w.format; 3];
        if prefill {
            let name = format!("gguf_prefill_trellis_{suffix}");
            p.call(
                Kernel::from(name.as_str()).constants(&codes),
                (n.div_ceil(64), w.rows / 128),
                128,
                &buffers[..12],
                &params,
            )
        } else {
            let (prefix, rows, threads) = if self.quads {
                ("", storage, 512)
            } else {
                ("s", if n <= 2 { 2 } else { n.next_multiple_of(8) }, 256)
            };
            let name = format!("gguf_matrix_trellis_{prefix}{suffix}_m{rows}");
            p.call(
                Kernel::from(name.as_str()).constants(&codes),
                w.rows / 128,
                threads,
                &buffers,
                &params,
            )
        }
    }
}
