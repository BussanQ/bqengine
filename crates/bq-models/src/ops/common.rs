// SPDX-License-Identifier: Apache-2.0
//! Shared row packing, rotary tables and vocabulary projection.
use super::{Epilogue, Linear, Moe};
use crate::{
    abi::*,
    descriptor::Descriptor,
    gpu::{Buf, Compute, Gpu},
    state::{Batch, CHUNK, MAX_LANES, VERIFY},
    weights::Layer,
};
use anyhow::{ensure, Result};
use bq_core::Family;

pub(crate) fn copy_rows(
    p: &mut Compute<'_>,
    from: &Buf,
    to: &Buf,
    params: RowCopyParams,
) -> Result<()> {
    let count = params.rows as usize * params.width as usize;
    p.call(
        "copy_rows_bf16",
        count.div_ceil(256),
        256,
        &[from, to],
        &params,
    )
}

pub(crate) struct Work {
    pub linear: Linear,
    pub moe: Option<Moe>,
    pub hidden: [Buf; 2],
    pub norm: Buf,
    pub branch: Buf,
    pub final_rows: Buf,
    pub taps: Buf,
    pub logits: Buf,
    pub head: Buf,
    pub rope: Rope,
    pub hidden_size: usize,
    tap_layers: Vec<usize>,
    family: Family,
}

impl Work {
    pub fn new(gpu: &Gpu, d: &Descriptor, lanes: usize) -> Result<Self> {
        let s = d.shape;
        let h = s.hidden;
        let taps = d.draft.taps.len();
        let bytes = CHUNK * h * 2;
        let bound = lanes * VERIFY;
        let mut linear = Linear::new(
            gpu,
            (h * taps)
                .max(s.inner)
                .max(d.draft.inner)
                .max(s.query * s.dim),
        )?;
        if d.trellis {
            linear.prepare_trellis(gpu, h.max(s.query * s.dim).max(s.gdn_heads() * 128))?;
        }
        Ok(Self {
            linear,
            moe: (s.experts > 0)
                .then(|| Moe::new(gpu, s, CHUNK, d.trellis))
                .transpose()?,
            hidden: [gpu.alloc(bytes)?, gpu.alloc(bytes)?],
            norm: gpu.alloc(bytes)?,
            branch: gpu.alloc(bytes)?,
            final_rows: gpu.alloc(bytes)?,
            taps: gpu.alloc(bytes * taps)?,
            logits: gpu.alloc(bound * s.vocab * 4)?,
            head: gpu.alloc(bound * h * 2)?,
            rope: Rope::new(gpu, d)?,
            tap_layers: d.draft.taps.clone(),
            hidden_size: h,
            family: s.family,
        })
    }

    pub fn tap(&self, layer: usize) -> Option<usize> {
        self.tap_layers.iter().position(|&t| t == layer)
    }

    pub fn mean(
        &self,
        p: &mut Compute<'_>,
        b: &Batch<'_>,
        slot: usize,
        streams: &Buf,
    ) -> Result<()> {
        let n = b.n - b.skip;
        if n == 0 {
            return Ok(());
        }
        let h = self.hidden_size;
        p.call(
            "hyper_connection_stream_mean_f32",
            (n, h / 256),
            256,
            &[&streams.at(b.skip * h * 16), &self.taps],
            &HyperStreamMeanParams {
                rows: n as u32,
                hidden: h as u32,
                streams: 4,
                row: 0,
                stride: (h * self.tap_layers.len()) as u32,
                column: (h * slot) as u32,
            },
        )
    }

    pub fn capture_as(
        &self,
        p: &mut Compute<'_>,
        b: &Batch<'_>,
        layer: usize,
        x: &Buf,
        kernel: &str,
    ) -> Result<()> {
        let n = b.n - b.skip;
        if n == 0 {
            return Ok(());
        }
        if let Some(index) = self.tap(layer) {
            let h = self.hidden_size as u32;
            p.call(
                kernel,
                (n * self.hidden_size).div_ceil(256),
                256,
                &[x, &self.taps],
                &RowCopyParams {
                    rows: n as u32,
                    width: h,
                    source_row: b.skip as u32,
                    source_stride: h,
                    destination_stride: h * self.tap_layers.len() as u32,
                    destination_column: h * index as u32,
                    ..Default::default()
                },
            )?;
        }
        Ok(())
    }

    pub fn capture(&self, p: &mut Compute<'_>, b: &Batch<'_>, layer: usize, x: &Buf) -> Result<()> {
        self.capture_as(p, b, layer, x, "copy_rows_bf16")
    }

    /// Prefill only needs the last logit of each completed prompt. A tree
    /// step uses all packed rows since any node can be accepted.
    pub fn project_head(&self, p: &mut Compute<'_>, head: &Layer, n: usize, x: &Buf) -> Result<()> {
        let w = &head["output.weight"];
        ensure!(
            self.logits.len >= n * w.rows * 4,
            "vocabulary batch exceeds workspace"
        );
        let prepared = matches!(self.family, Family::Qwen4 | Family::FlashNext)
            && std::ptr::eq(x, &self.final_rows)
            && self.linear.table_input(w, n);
        self.linear
            .one(p, n, x, w, &self.logits, Epilogue::F32, prepared)?;
        if matches!(self.family, Family::Inkling | Family::Muse) {
            let (tokens, softcap) = if self.family == Family::Muse {
                (w.rows as u32, 20.)
            } else {
                (200058, 30.)
            };
            let params = LogitFinishParams {
                rows: n as u32,
                vocabulary: w.rows as u32,
                tokens,
                softcap,
                ranked: 0,
            };
            p.call(
                "logit_finish",
                (w.rows.div_ceil(256), n),
                256,
                &[&self.logits, &self.logits],
                &params,
            )?;
        }
        Ok(())
    }

    pub fn last_rows(&self, p: &mut Compute<'_>, indices: &[usize]) -> Result<()> {
        let h = self.hidden_size;
        for (j, &i) in indices.iter().enumerate() {
            copy_rows(
                p,
                &self.final_rows.at(i * h * 2),
                &self.head.at(j * h * 2),
                RowCopyParams {
                    rows: 1,
                    width: h as u32,
                    source_stride: h as u32,
                    destination_stride: h as u32,
                    ..Default::default()
                },
            )?;
        }
        Ok(())
    }
}

pub(crate) struct Rope {
    pub tc: Buf,
    pub ts: Buf,
    pub dc: Buf,
    pub ds: Buf,
    target_pos: Buf,
    pub draft_pos: Buf,
    pub target_freq: Buf,
    draft_freq: Buf,
    pairs: usize,
    pub scale: f32,
}

// Reference powers are evaluated in f64 and then rounded once. At
// million-token positions a one-ulp error can visibly rotate a pair.
// Only the target stretches beyond its native context. DFlash keeps
// the draft's original frequencies and its rolling 2048-token window.
fn inverse(theta: f32, pairs: usize, native: u32, context: u32) -> (Vec<f32>, f32) {
    let factor = if context > native {
        f64::from(context) / f64::from(native)
    } else {
        1.
    };
    let correction = |rotations: f64| {
        pairs as f64 * (f64::from(native) / (rotations * std::f64::consts::TAU)).ln()
            / f64::from(theta).ln()
    };
    let low = correction(32.).floor().max(0.);
    let mut high = correction(1.).ceil().min((pairs * 2 - 1) as f64);
    if low == high {
        high += 0.001;
    }
    let freqs = (0..pairs)
        .map(|i| {
            let power = f64::from(theta).powf(f64::from(i as f32 / pairs as f32)) as f32;
            if factor == 1. {
                return power.recip();
            }
            let kept = 1. - ((i as f32 - low as f32) / (high - low) as f32).clamp(0., 1.);
            (factor as f32 * power).recip() * (1. - kept) + power.recip() * kept
        })
        .collect();
    (freqs, (0.1 * factor.ln() + 1.) as f32)
}

impl Rope {
    fn new(gpu: &Gpu, d: &Descriptor) -> Result<Self> {
        let family = d.shape.family;
        let pairs = match family {
            Family::Inkling | Family::Nemo => 0,
            Family::Muse | Family::Flint => 64,
            _ => 32,
        };
        let bytes = CHUNK * 64 * 4;
        let theta = match family {
            Family::Flint => 10000.,
            Family::Muse => 500000.,
            _ => 1e7,
        };
        let (target, scale) = inverse(theta, pairs.max(1), d.shape.native, d.info.context);
        let (draft, _) = inverse(d.draft.theta, 64, 1, 1);
        Ok(Self {
            tc: gpu.alloc(bytes)?,
            ts: gpu.alloc(bytes)?,
            dc: gpu.alloc(bytes)?,
            ds: gpu.alloc(bytes)?,
            target_pos: gpu.alloc(CHUNK * 12)?,
            draft_pos: gpu.alloc(CHUNK * 4)?,
            target_freq: gpu.upload(&target)?,
            draft_freq: gpu.upload(&draft)?,
            pairs,
            scale,
        })
    }

    pub fn prefill(
        &self,
        p: &mut Compute<'_>,
        b: &Batch<'_>,
        xyz: Option<&[[u32; 3]]>,
    ) -> Result<()> {
        let mut target = Vec::with_capacity(b.n);
        let mut draft = Vec::with_capacity(b.n);
        for s in &b.seq {
            for r in 0..s.rows {
                target.push([(s.rotary + r) as u32; 3]);
                draft.push((s.pos + r) as u32);
            }
        }
        self.target_pos.write(xyz.unwrap_or(&target));
        if self.pairs == 0 && b.skip == b.n {
            return Ok(());
        }
        self.build(p, b.n, &draft[b.skip..])
    }

    pub fn draft(&self, p: &mut Compute<'_>, anchors: &[usize], steps: usize) -> Result<()> {
        let pos = anchors
            .iter()
            .flat_map(|&a| (a..a + steps).map(|v| v as u32))
            .collect::<Vec<_>>();
        self.build(p, 0, &pos)
    }

    fn build(&self, p: &mut Compute<'_>, rows: usize, draft: &[u32]) -> Result<()> {
        self.draft_pos.write(draft);
        self.tables(p, rows, draft.len())
    }
    pub fn tables(&self, p: &mut Compute<'_>, rows: usize, draft: usize) -> Result<()> {
        let name = if self.pairs == 64 {
            "rope_build_tables_p64"
        } else {
            "rope_build_tables"
        };
        let params = RopeTableParams {
            target_rows: if self.pairs == 0 { 0 } else { rows as u32 },
            draft_rows: draft as u32,
            target_scale: self.scale,
        };
        p.call(
            name,
            (64 * draft.max(rows)).div_ceil(256),
            256,
            &[
                &self.target_pos,
                &self.draft_pos,
                &self.target_freq,
                &self.draft_freq,
                &self.tc,
                &self.ts,
                &self.dc,
                &self.ds,
            ],
            &params,
        )
    }

    pub fn restore(&self, p: &mut Compute<'_>, start: usize, rows: usize) -> Result<()> {
        p.call(
            "rope_build_draft_range_tables",
            (64 * rows).div_ceil(256),
            256,
            &[&self.draft_freq, &self.dc, &self.ds],
            &RopeRangeParams {
                rows: rows as u32,
                start_position: start as u32,
            },
        )
    }

    pub fn tree(&self, p: &mut Compute<'_>, b: &Batch<'_>) -> Result<()> {
        if self.pairs == 0 {
            return Ok(());
        }
        let mut anchors = [0; MAX_LANES];
        for (a, s) in anchors.iter_mut().zip(&b.seq) {
            *a = s.rotary as u32;
        }
        let name = if self.pairs == 64 {
            "rope_build_tree_tables_p64"
        } else {
            "rope_build_tree_tables"
        };
        p.call(
            name,
            (b.bound, b.lanes()),
            self.pairs,
            &[&b.layout, &b.tree, &self.target_freq, &self.tc, &self.ts],
            &RopeTreeParams {
                lanes: b.lanes() as u32,
                rows: b.n as u32,
                target_scale: self.scale,
                anchors,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn yarn_preserves_fast_pairs_and_scales_slow_pairs() {
        let (plain, one) = inverse(1e7, 32, 262144, 262144);
        let (extended, scale) = inverse(1e7, 32, 262144, 524288);
        assert_eq!(one, 1.);
        assert_eq!(extended[0], plain[0]);
        assert_eq!(extended[31], plain[31] * 0.5);
        assert!((scale - 1.0693147).abs() < 1e-6);
        assert!(extended.windows(2).all(|v| v[0] > v[1]));
    }
}
