//! Rust bindings for the Splash 1.9.3 GGUF kernels adapted for Inkling.
//! A projection owns a single buffer containing two code planes and metadata.
//! No pointer supplied by a model file is used as a GPU address.
use super::{Buffer, Gpu, Linear, Pass};
use crate::text::{
    inkling::{Work, EXPERT_TILE_ROWS, TILE_BATCH},
    Activations, Phase,
};
use crate::{autoreleasepool, compile};
use anyhow::{anyhow, ensure, Context, Result};
use bq_tensor::{Kind, Matrix};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCompileOptions, MTLComputeCommandEncoder, MTLDevice, MTLGPUFamily,
    MTLLanguageVersion, MTLSize,
};

const SOURCE: &str = concat!(
    include_str!("../../../../../kernels/inkling/splash/tables.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/formats.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/repack.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/staging.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/register.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/convolution.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/normalization.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/dense.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/experts.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/gates.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/relative.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/sampling.metal")
);

const KERNELS: &[&str] = &[
    "ink_tile_embed",
    "ink_tile_norm",
    "ink_scaled_queries",
    "ink_convolve_kv",
    "ink_prompt_residual",
    "ink_convolve_residual",
    "ink_float_bf16",
    "ink_float_f32",
    "ink_race_partial",
    "ink_race_pick",
    "ink_tree_noise",
    "ink_boundary",
    "ink_next_pass",
    "block_residual_mix",
    "block_residual_mix_norm",
    "block_residual_mix_messages",
    "ink_gate_down",
    "ink_gate_apply",
    "ink_gate_prefill",
    "ink_bias_table",
    "ink_relative_prompt_window",
    "ink_relative_prompt_full",
    "ink_relative_window",
    "ink_relative_full",
    "ink_relative_tree_window",
    "ink_relative_tree_full",
    "ink_branch_pages",
    "ink_planes",
    "ink_affine_planes",
    "ink_prepare",
    "ink_join_q80",
    "ink_join_q856",
    "ink_join_q456",
    "ink_join_iq345",
    "ink_join_af4g64",
    "ink_sg_q80",
    "ink_sg_q4k",
    "ink_sg_q5k",
    "ink_sg_q6k",
    "ink_sg_iq3xxs",
    "ink_sg_iq4xs",
    "ink_sg_af4g64",
    "ink_matrix_q80",
    "ink_matrix_q4k",
    "ink_matrix_q5k",
    "ink_matrix_q6k",
    "ink_matrix_iq3xxs",
    "ink_matrix_iq4xs",
    "ink_matrix_af4g64",
    "ink_expert_groups",
    "ink_gather_rows",
    "ink_reduce_rows",
    "ink_reduce_convolution",
    "ink_gu_iq1s",
    "ink_gu_iq2xxs",
    "ink_gu_iq2xs",
    "ink_gu_iq2s",
    "ink_down_q20",
    "ink_down_nvfp464",
    "ink_chain_iq1s_q20",
    "ink_chain_iq2xxs_q20",
    "ink_chain_iq2xs_q20",
    "ink_chain_iq2s_q20",
    "ink_chain_iq1s_nvfp464",
    "ink_chain_iq2xxs_nvfp464",
    "ink_chain_iq2xs_nvfp464",
    "ink_chain_iq2s_nvfp464",
];

const MAX_INPUT: usize = 4 * 2304;
const MAX_SPLITS: usize = 8;
const SPLIT_WIDTH: usize = 6912;

pub(super) struct Scratch {
    table: Buffer,
    sums: Buffer,
    partials: Buffer,
    counters: Buffer,
    tiles: Buffer,
    reverse: Buffer,
    grid: Buffer,
}

#[derive(Clone, Copy)]
pub(super) struct Planes {
    format: u32,
    second: u32,
    meta: u32,
}

#[derive(Clone, Copy)]
struct Format {
    id: u32,
    primary: usize,
    secondary: usize,
    metadata: usize,
    groups: usize,
}

pub(super) fn uses_planes(m: Matrix<'_>, rows: usize) -> bool {
    Format::for_tensor(m.kind(), rows != m.rows(), false).is_some()
}

impl Format {
    fn for_tensor(kind: Kind, expert: bool, draft: bool) -> Option<Self> {
        // IDs and bytes per 32 input values are from QuantFormat.h. Several
        // groups share one metadata entry. Q6_K pads that entry to 20 bytes.
        let (id, primary, secondary, metadata, groups) = match (kind, expert, draft) {
            (Kind::Q4K, false, false) => (0, 16, 0, 16, 8),
            (Kind::Iq4Xs, false, false) => (1, 16, 0, 8, 8),
            (Kind::Q5K, false, false) => (3, 16, 4, 16, 8),
            (Kind::Q6K, false, false) => (4, 16, 8, 20, 8),
            (Kind::Q8_0, false, false) => (6, 32, 0, 2, 1),
            (Kind::Iq3Xxs, false, false) => (9, 12, 0, 2, 8),
            (Kind::Iq2Xxs, true, false) => (10, 8, 0, 2, 8),
            (Kind::Iq2Xs, true, false) => (11, 8, 1, 2, 8),
            (Kind::Iq2S, true, false) => (12, 8, 2, 2, 8),
            (Kind::Iq1S, true, false) => (13, 4, 2, 2, 8),
            (Kind::BF16, false, true) => (26, 16, 0, 4, 2),
            (Kind::Q2_0, true, false) => (43, 8, 0, 2, 2),
            (Kind::NvFp4, true, false) => (44, 16, 0, 8, 2),
            _ => return None,
        };
        Some(Self {
            id,
            primary,
            secondary,
            metadata,
            groups,
        })
    }

    fn layout(self, cols: usize, rows: usize) -> Result<(Planes, usize)> {
        ensure!(
            cols.is_multiple_of(32 * self.groups) && rows.is_multiple_of(64),
            "incomplete Inkling tile"
        );
        let groups = rows
            .checked_mul(cols / 32)
            .context("Inkling plane size overflow")?;
        let second = groups
            .checked_mul(self.primary)
            .context("Inkling code size overflow")?;
        let meta = groups
            .checked_mul(self.primary + self.secondary)
            .context("Inkling code size overflow")?;
        let bytes = (groups / self.groups)
            .checked_mul(self.metadata)
            .and_then(|v| meta.checked_add(v))
            .context("Inkling metadata overflow")?;
        ensure!(
            bytes <= u32::MAX as usize,
            "Inkling planes exceed 32-bit indices"
        );
        Ok((
            Planes {
                format: self.id,
                second: second as u32,
                meta: meta as u32,
            },
            bytes,
        ))
    }
}

impl Gpu {
    pub(in crate::text) fn supports_inkling_tiles(&self) -> bool {
        // MatmulLanePairs is specific to Apple9. Apple10 also advertises
        // Apple9 compatibility, but uses the quad layout in these kernels.
        let device = &self.metal.device;
        objc2::available!(macos = 26.0)
            && device.supportsFamily(MTLGPUFamily::Metal4)
            && device.supportsFamily(MTLGPUFamily::Apple9)
            && !device.supportsFamily(MTLGPUFamily::Apple10)
    }

    pub(in crate::text) fn relative_bias(&self, source: Buffer) -> Result<Buffer> {
        if !self.inkling_tiles() {
            return Ok(source);
        }
        let table = self.floats(1152 * 16)?;
        self.execute(1, |p| {
            p.grid(
                "ink_bias_table",
                (1152 * 16 / 128, 1),
                4,
                &[&source, &table],
                &[],
            )
        })?;
        Ok(table)
    }

    pub(in crate::text) fn enable_inkling_tiles(&mut self) -> Result<()> {
        ensure!(
            self.inkling && self.activations == Activations::Bf16,
            "Inkling tiles require BF16 inputs"
        );
        autoreleasepool(|_| -> Result<()> {
            let opts = MTLCompileOptions::new();
            opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
            let library = self
                .metal
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(SOURCE), Some(&opts))
                .map_err(|e| anyhow!("compiling Inkling projection kernels: {e:?}"))?;
            for &name in KERNELS {
                self.kernels
                    .insert(name, compile(&self.metal.device, &library, name)?);
            }
            Ok(())
        })?;
        self.ink_tiles = Some(Scratch {
            table: self.metal.allocate(8 * MAX_INPUT * 2)?,
            sums: self.floats(MAX_INPUT / 32 * 8 * 3)?,
            partials: self.floats(MAX_SPLITS * 8 * SPLIT_WIDTH)?,
            counters: self.metal.upload(&[0u32; 2 * SPLIT_WIDTH / 64])?,
            // At most one partial tile per expert. Full prefill tiles
            // have at least 32 rows. Decode has at most 64 live routes.
            tiles: self.floats(3 * (128 + 8 * TILE_BATCH / 32))?,
            reverse: self.floats(8 * TILE_BATCH)?,
            grid: self.floats(12 + 64 * 37)?,
        });
        Ok(())
    }

    pub(in crate::text) fn inkling_tiles(&self) -> bool {
        self.ink_tiles.is_some()
    }

    pub(in crate::text) fn pack_inkling(
        &self,
        m: Matrix<'_>,
        rows: usize,
        mapped: Option<(Buffer, usize)>,
        draft: bool,
    ) -> Result<Linear> {
        let expert = m.rows() != rows;
        let format = Format::for_tensor(m.kind(), expert, draft)
            .context("unexpected Inkling projection format")?;
        if expert {
            ensure!(
                rows == 2304
                    && m.rows() == 128 * rows
                    && m.cols()
                        == if matches!(m.kind(), Kind::Q2_0 | Kind::NvFp4) {
                            1152
                        } else {
                            2304
                        },
                "invalid Inkling expert shape"
            );
        } else {
            ensure!(
                m.cols() <= MAX_INPUT
                    && m.cols()
                        .is_multiple_of(if format.groups == 1 { 64 } else { 256 }),
                "invalid Inkling register input width"
            );
        }
        let stride = u32::try_from(m.kind().stride(m.cols())?)?;
        let (layout, bytes) = format.layout(m.cols(), m.rows())?;
        let (src, offset) = match mapped {
            Some((data, offset)) => {
                ensure!(
                    expert
                        && offset
                            .checked_add(m.bytes().len())
                            .is_some_and(|n| n <= data.length()),
                    "invalid mapped Inkling expert range"
                );
                (data, offset)
            }
            None => (self.metal.upload(m.bytes())?, 0),
        };
        let data = self.metal.allocate(bytes)?;
        let cols = u32::try_from(m.cols())?;
        let desc = [
            cols,
            u32::try_from(m.rows())?,
            format.id,
            stride,
            layout.second,
            layout.meta,
            u32::try_from(offset)?,
        ];
        if draft {
            let invalid = self.metal.upload(&[0u32])?;
            let groups = m.rows() * (m.cols() / 64);
            self.execute(1, |p| {
                p.grid(
                    "ink_affine_planes",
                    (groups.div_ceil(128), 1),
                    4,
                    &[&src, &data, &invalid],
                    &desc,
                )
            })?;
            let mut flag = [0.0];
            super::get(&invalid, 0, &mut flag);
            ensure!(flag[0].to_bits() == 0, "nonfinite Inkling draft projection");
        } else {
            let groups = m.rows() * (m.cols() / 32);
            self.execute(1, |p| {
                p.grid(
                    "ink_planes",
                    (groups.div_ceil(128), 1),
                    4,
                    &[&src, &data],
                    &desc,
                )
            })?;
        }
        // Only the packed buffer survives the upload. No persistent GGUF
        // mapping and no duplicate stack are counted against the budget.
        Ok(Linear {
            data,
            offset: 0,
            cols,
            rows: u32::try_from(rows)?,
            stride,
            kind: m.kind(),
            packed_head: false,
            planes: Some(layout),
        })
    }
}

impl Pass<'_> {
    pub(in crate::text) fn ink_embed(&self, x: &Buffer, weight: &Buffer) {
        if self.uses_inkling_tiles() {
            self.grid("ink_tile_embed", (self.n, 1), 8, &[x, weight], &[]);
        } else {
            self.run("ink_embed", 1, &[x, weight], &[]);
        }
    }

    pub(in crate::text) fn ink_norm(&self, x: &Buffer, weight: &Buffer, dst: &Buffer) {
        if self.uses_inkling_tiles() {
            self.grid("ink_tile_norm", (self.n, 1), 8, &[x, weight, dst], &[]);
        } else {
            self.run("ink_norm", 1, &[x, weight, dst], &[]);
        }
    }

    pub(in crate::text) fn uses_inkling_tiles(&self) -> bool {
        self.gpu.inkling_tiles()
    }
    pub(super) fn packed_projection(
        &self,
        w: &Linear,
        layout: Planes,
        x: &Buffer,
        y: &Buffer,
        start: usize,
        n: usize,
    ) {
        let scratch = self
            .gpu
            .ink_tiles
            .as_ref()
            .expect("Inkling projection scratch");
        let (sg, tile) = match w.kind {
            Kind::Q8_0 => ("ink_sg_q80", "ink_matrix_q80"),
            Kind::Q4K => ("ink_sg_q4k", "ink_matrix_q4k"),
            Kind::Q5K => ("ink_sg_q5k", "ink_matrix_q5k"),
            Kind::Q6K => ("ink_sg_q6k", "ink_matrix_q6k"),
            Kind::Iq3Xxs => ("ink_sg_iq3xxs", "ink_matrix_iq3xxs"),
            Kind::Iq4Xs => ("ink_sg_iq4xs", "ink_matrix_iq4xs"),
            Kind::BF16 => ("ink_sg_af4g64", "ink_matrix_af4g64"),
            _ => unreachable!("expert matrix used as a dense projection"),
        };
        let blocks = w.rows as usize / 64;
        // The IQ4_XS vocabulary head reads just the last prompt row, with
        // no padding after it. Keep its reduction identical to decode.
        if self.phase == Phase::Prefill && !(w.kind == Kind::Iq4Xs && n <= 8) {
            // Gguf.h partitions 16-row fragments into the fewest groups
            // of three (48 rows) and two (32). Each group walks one
            // column tile alongside a neighbor to reuse the same planes.
            let fragments = n.div_ceil(16).max(2);
            let short = (3 - fragments % 3) % 3;
            let whole = (fragments - 2 * short) / 3;
            assert!((start + fragments * 16) * w.cols as usize <= x.length() / 2);
            self.grid(
                tile,
                (blocks * (whole + short), 1),
                2,
                &[&w.data, x, y],
                &[
                    w.cols,
                    whole as u32,
                    w.rows,
                    start as u32,
                    n as u32,
                    layout.second,
                    layout.meta,
                ],
            );
            return;
        }
        assert!((1..=8).contains(&n));
        self.grid(
            "ink_prepare",
            (w.cols as usize / 32, 1),
            4,
            &[x, &scratch.table, &scratch.sums],
            &[w.cols, start as u32, n as u32],
        );
        let mut splits = match w.rows {
            0..=576 => 8,
            577..=1024 => 4,
            2304 if w.kind == Kind::BF16 && w.cols > 2304 => 4,
            1025..=6912 => 2,
            _ => 1,
        };
        while splits > 1 && w.cols as usize / 256 < splits {
            splits /= 2;
        }
        assert!(splits == 1 || (w.rows as usize <= SPLIT_WIDTH && splits <= MAX_SPLITS));
        self.grid(
            sg,
            (blocks, splits),
            4,
            &[
                &w.data,
                &scratch.table,
                &scratch.sums,
                y,
                &scratch.partials,
                &scratch.counters,
            ],
            &[
                w.cols,
                splits as u32,
                w.rows,
                0,
                n as u32,
                layout.second,
                layout.meta,
            ],
        );
    }

    // The Q, gate and relative heads share an input. K/V may only share
    // one when the residual mix and both loop controls are identical.
    pub(in crate::text) fn joint(&self, x: &Buffer, outputs: &[(&Linear, &Buffer)]) {
        let fallback = || {
            for &(w, y) in outputs {
                self.mul(w, x, y);
            }
        };
        let Some(s) = self.gpu.ink_tiles.as_ref() else {
            return fallback();
        };
        if self.phase != Phase::Decode || !(2..=3).contains(&outputs.len()) || self.n > 8 {
            return fallback();
        }
        let mut params = [0u32; 14];
        let mut total = 0usize;
        let mut formats = 0u32;
        for (i, &(w, y)) in outputs.iter().enumerate() {
            let Some(planes) = w.planes else {
                return fallback();
            };
            if w.cols != 2304 || planes.format >= 32 || w.kind == Kind::Iq4Xs {
                return fallback();
            }
            assert!(y.length() / 4 >= self.n * w.rows as usize);
            total += w.rows as usize;
            formats |= 1 << planes.format;
            params[2 + i * 4..6 + i * 4].copy_from_slice(&[
                w.rows,
                planes.second,
                planes.meta,
                planes.format,
            ]);
        }
        assert!(x.length() / 2 >= self.n * 2304);
        let splits = if total <= 2048 { 4usize } else { 2 };
        if total > 2 * SPLIT_WIDTH || total * splits > MAX_SPLITS * SPLIT_WIDTH {
            return fallback();
        }
        let has_only = |mask: u32| formats & !mask == 0;
        let name = if has_only(1 << 6) {
            "ink_join_q80"
        } else if has_only(1 << 26) {
            "ink_join_af4g64"
        } else if has_only((1 << 6) | (1 << 4) | (1 << 3)) {
            "ink_join_q856"
        } else if has_only(1 | (1 << 3) | (1 << 4)) {
            "ink_join_q456"
        } else if has_only(1 | (1 << 3) | (1 << 9)) {
            "ink_join_iq345"
        } else {
            return fallback();
        };
        params[0] = splits as u32;
        params[1] = self.n as u32;
        self.grid(
            "ink_prepare",
            (2304 / 32, 1),
            4,
            &[x, &s.table, &s.sums],
            &[2304, 0, self.n as u32],
        );
        let (a, ya) = outputs[0];
        let (b, yb) = outputs[1];
        let (c, yc) = outputs.get(2).copied().unwrap_or((b, yb));
        self.grid(
            name,
            (total / 64, splits),
            4,
            &[
                &s.table,
                &s.sums,
                &a.data,
                &b.data,
                &c.data,
                ya,
                yb,
                yc,
                &s.partials,
                &s.counters,
            ],
            &params,
        );
    }

    pub(in crate::text) fn relative(
        &self,
        b: &Work,
        kv: &Buffer,
        bias: &Buffer,
        origin: u32,
        cap: u32,
        global: bool,
    ) {
        let scratch = self
            .gpu
            .ink_tiles
            .as_ref()
            .expect("Inkling attention scratch");
        let mut params = [0u32; 4 + 8 * 3];
        params[..3].copy_from_slice(&[origin, cap, self.n as u32]);
        // A tree whose suffix stays on one page can share every K/V
        // product. At a page seam the logical and physical tokens may
        // fall in different softmax steps, so materialize the branch.
        let tree = self.phase == Phase::Decode
            && self.paths.0[0] != 0
            && origin as usize % 32 + self.n <= 32;
        let mut parts = 0;
        let mut splits = 1;
        if self.phase == Phase::Decode {
            // A chain shares every logical KV page. A sibling starts its own
            // contiguous run. Only the last two pages can differ by branch.
            assert!((1..=8).contains(&self.n));
            if tree {
                for i in 0..self.n {
                    params[7 + i] = (1 << i)
                        | if i == 0 {
                            0
                        } else {
                            params[7 + self.paths.parent(i)]
                        };
                }
            }
            let mut first = 0;
            while first < self.n {
                let mut end = first + 1;
                while end < self.n && (tree || self.paths.parent(end) + 1 == end) {
                    end += 1;
                }
                let depth = self.paths.depth(first);
                let at = 4 + 3 * parts;
                params[at..at + 3].copy_from_slice(&[
                    first as u32,
                    (end - first) as u32,
                    depth as u32,
                ]);
                let pos = origin as usize + depth;
                let begin = if global {
                    0
                } else {
                    pos.saturating_sub(1023) / 128
                };
                splits = splits.max(((pos + end - first).div_ceil(128) - begin).min(32));
                first = end;
                parts += 1;
            }
            params[3] = splits as u32;
            if parts > 1 {
                let rows = ((origin as usize % 32 + self.n).div_ceil(32)) * 32;
                self.dispatch(
                    "ink_branch_pages",
                    rows * 16,
                    parts - 1,
                    &[kv, &b.control],
                    &params,
                );
            }
        } else {
            parts = ((origin as usize * 3) % 32 + 3 * self.n).div_ceil(32);
        }
        let name = match (self.phase, global, tree) {
            (Phase::Prefill, true, _) => "ink_relative_prompt_full",
            (Phase::Prefill, false, _) => "ink_relative_prompt_window",
            (Phase::Decode, true, true) => "ink_relative_tree_full",
            (Phase::Decode, true, false) => "ink_relative_full",
            (Phase::Decode, false, true) => "ink_relative_tree_window",
            (Phase::Decode, false, false) => "ink_relative_window",
        };
        // Before MoE, pair can hold 8 branches x 8 KV heads x 32 splits
        // of 32 fused queries with 128 FP32 components each.
        self.grid(
            name,
            (8 * splits, parts),
            4,
            &[
                &b.q,
                &b.rel,
                kv,
                &b.control,
                bias,
                &b.gate,
                &b.sink,
                &b.context,
                &b.pair,
                &b.message,
                &scratch.counters,
            ],
            &params,
        );
    }

    pub(in crate::text) fn message_gates(
        &self,
        b: &Work,
        weights: &Buffer,
        norms: [&Buffer; 3],
        queries: u32,
        ffn: bool,
    ) {
        let s = self.gpu.ink_tiles.as_ref().expect("Inkling gate scratch");
        let count = if ffn { 1 } else { 3 };
        // Use the same prefill partition at a checkpoint boundary as in
        // a full 512-token batch. Each pass has 12 gate/split pairs.
        let parts = if self.phase == Phase::Decode {
            18
        } else {
            12 / count
        };
        let prefill = self.phase == Phase::Prefill;
        let slices = if prefill {
            1
        } else if ffn {
            6
        } else {
            4
        };
        let hidden = 2304;
        let (k, v) = if queries == 3 { (1, 2) } else { (0, 0) };
        let params = [
            self.n as u32,
            hidden,
            count,
            queries * hidden,
            self.n as u32 * hidden,
            parts,
            slices,
            0,
            k,
            v,
            if ffn { 3 } else { 0 },
            1,
            2,
        ];
        // Before the expert passes, their temporary buffers hold the
        // residual mix and the partial 64-wide gate projections.
        self.grid(
            "ink_gate_down",
            ((count * parts) as usize, self.n.div_ceil(16)),
            8,
            &[&b.pair, &b.bank, &b.low, weights, &b.gated],
            &params,
        );
        self.grid(
            if prefill {
                "ink_gate_prefill"
            } else {
                "ink_gate_apply"
            },
            (
                (count * slices) as usize,
                self.n.div_ceil(if prefill { 16 } else { 8 }),
            ),
            if prefill { 24 } else { (72 / slices) as usize },
            &[
                &b.pair,
                &b.bank,
                &b.low,
                &b.gated,
                weights,
                norms[0],
                norms[1],
                norms[2],
                &b.norm[0],
                &b.norm[1],
                &b.norm[2],
                &b.adjusted,
                &s.counters,
            ],
            &params,
        );
    }

    pub(in crate::text) fn packed_experts(
        &self,
        gu: &Linear,
        down: &Linear,
        scale_up: &Buffer,
        scale_down: &Buffer,
        b: &Work,
    ) {
        let scratch = self.gpu.ink_tiles.as_ref().expect("Inkling expert scratch");
        let gu_layout = gu.planes.expect("packed gate/up");
        let down_layout = down.planes.expect("packed down");
        let decode = self.phase == Phase::Decode;
        assert!((1..=if decode { 8 } else { TILE_BATCH }).contains(&self.n));
        // Long prompts have enough routes per expert to reuse the weight
        // planes over three 16-row fragments instead of two.
        let rows = if decode {
            8
        } else if self.n < 1024 {
            32
        } else {
            EXPERT_TILE_ROWS
        };
        self.grid(
            "ink_expert_groups",
            (1, 1),
            4,
            &[
                &b.ids,
                &scratch.tiles,
                &scratch.grid,
                &b.groups,
                &scratch.reverse,
            ],
            &[(self.n * 8) as u32, rows as u32],
        );
        let dispatch = |name: &str, bufs: &[&Buffer], params: &[u32], offset: usize| {
            self.bind(name, bufs, params);
            // SAFETY: ink_expert_groups writes the 3 aligned grids and initializes
            // all counters. Input and intermediate storage include tail padding.
            unsafe {
                self.encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    &scratch.grid,offset,MTLSize{width:64,height:1,depth:1});
            }
        };
        if decode {
            let name = match (gu.kind, down.kind) {
                (Kind::Iq1S, Kind::Q2_0) => "ink_chain_iq1s_q20",
                (Kind::Iq2Xxs, Kind::Q2_0) => "ink_chain_iq2xxs_q20",
                (Kind::Iq2Xs, Kind::Q2_0) => "ink_chain_iq2xs_q20",
                (Kind::Iq2S, Kind::Q2_0) => "ink_chain_iq2s_q20",
                (Kind::Iq1S, Kind::NvFp4) => "ink_chain_iq1s_nvfp464",
                (Kind::Iq2Xxs, Kind::NvFp4) => "ink_chain_iq2xxs_nvfp464",
                (Kind::Iq2Xs, Kind::NvFp4) => "ink_chain_iq2xs_nvfp464",
                (Kind::Iq2S, Kind::NvFp4) => "ink_chain_iq2s_nvfp464",
                _ => unreachable!("validated expert formats"),
            };
            dispatch(
                name,
                &[
                    &b.norm[0],
                    &scratch.tiles,
                    &b.groups,
                    &scratch.grid,
                    &gu.data,
                    scale_up,
                    &down.data,
                    scale_down,
                    &b.gated,
                    &b.expert_out,
                ],
                &[
                    gu_layout.second,
                    gu_layout.meta,
                    down_layout.second,
                    down_layout.meta,
                ],
                32,
            );
        } else {
            // The intermediate is complete before the down dispatch, so the
            // grouped input can share its backing allocation with the output.
            self.grid(
                "ink_gather_rows",
                (9, self.n),
                8,
                &[&b.norm[0], &b.groups, &b.pair],
                &[],
            );
            let first = match gu.kind {
                Kind::Iq1S => "ink_gu_iq1s",
                Kind::Iq2Xxs => "ink_gu_iq2xxs",
                Kind::Iq2Xs => "ink_gu_iq2xs",
                Kind::Iq2S => "ink_gu_iq2s",
                _ => unreachable!("validated gate/up"),
            };
            let second = if down.kind == Kind::Q2_0 {
                "ink_down_q20"
            } else {
                "ink_down_nvfp464"
            };
            dispatch(
                first,
                &[
                    &b.pair,
                    &scratch.tiles,
                    &b.groups,
                    &gu.data,
                    scale_up,
                    &b.gated,
                ],
                &[gu_layout.second, gu_layout.meta],
                0,
            );
            dispatch(
                second,
                &[
                    &b.gated,
                    &scratch.tiles,
                    &down.data,
                    scale_down,
                    &b.expert_out,
                ],
                &[down_layout.second, down_layout.meta],
                16,
            );
        }
    }

    pub(in crate::text) fn prompt_residual(
        &self,
        b: &Work,
        weights: &Buffer,
        ring: &Buffer,
        pos: u32,
        offset: u32,
        replace: bool,
    ) {
        assert!(self.phase == Phase::Prefill && (9..=TILE_BATCH).contains(&self.n));
        // Each thread carries four channels through 16 successive rows.
        // Spread shorter prompts over more threadgroups.
        let tiles = self.n.div_ceil(16);
        let groups = if tiles <= 16 { 9 } else { 1 };
        self.grid(
            "ink_prompt_residual",
            (groups, tiles),
            18 / groups,
            &[&b.output, weights, ring, &b.hidden],
            &[pos, self.n as u32, offset, replace as u32],
        );
    }

    pub(in crate::text) fn reduce_convolution(
        &self,
        b: &Work,
        weights: &Buffer,
        ring: &Buffer,
        pos: u32,
    ) {
        let scratch = self.gpu.ink_tiles.as_ref().expect("Inkling expert scratch");
        assert!((1..=8).contains(&self.n));
        self.grid(
            "ink_reduce_convolution",
            (72, 1),
            self.n,
            &[
                &b.expert_out,
                &scratch.reverse,
                &b.weights,
                weights,
                ring,
                &b.hidden,
            ],
            &[pos],
        );
    }

    pub(in crate::text) fn reduce_experts(&self, b: &Work) {
        let scratch = self.gpu.ink_tiles.as_ref().expect("Inkling expert scratch");
        self.dispatch(
            "ink_reduce_rows",
            18,
            self.n,
            &[&b.expert_out, &scratch.reverse, &b.weights, &b.output],
            &[],
        );
    }
}

#[cfg(test)]
mod tests;
