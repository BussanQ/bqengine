//! Rust bindings for the Splash 1.9.3 GGUF kernels shared by Inkling and Qwen4.
//! A projection owns a single buffer containing two code planes and metadata.
//! No pointer supplied by a model file is used as a GPU address.
use super::{Buffer, Gpu, Linear, Pass};
use crate::text::{inkling::TILE_BATCH, Activations, Phase};
use crate::{autoreleasepool, compile};
use anyhow::{anyhow, ensure, Context, Result};
use bq_tensor::{Kind, Matrix};
use objc2_foundation::NSString;
use objc2_metal::{MTLBuffer, MTLCompileOptions, MTLDevice, MTLGPUFamily, MTLLanguageVersion};

const MAX_PROMPT: usize = if TILE_BATCH > super::super::QWEN_TILE_BATCH {
    TILE_BATCH
} else {
    super::super::QWEN_TILE_BATCH
};
pub(super) const PROJECTIONS: &str = concat!(
    include_str!("../../../../../kernels/inkling/splash/tables.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/formats.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/repack.metal"),
    "\n",
    include_str!("../../../../../kernels/quant/af4g64.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/staging.metal"),
    "\n",
    include_str!("../../../../../kernels/inkling/splash/register.metal"),
    "\n",
);
const PROJECTION_KERNELS: &[&str] = &[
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
];
const MAX_INPUT: usize = 10240;
const MAX_SPLITS: usize = 8;
const SPLIT_WIDTH: usize = 6912;
const PARTIAL_COLUMNS: usize = MAX_SPLITS * SPLIT_WIDTH;

pub(super) struct Scratch {
    pub(super) table: Buffer,
    pub(super) sums: Buffer,
    pub(super) partials: Buffer,
    pub(super) counters: Buffer,
    pub(super) tiles: Buffer,
    pub(super) reverse: Buffer,
    pub(super) grid: Buffer,
}

#[derive(Clone, Copy)]
pub(super) struct Planes {
    pub(super) format: u32,
    pub(super) second: u32,
    pub(super) meta: u32,
}

#[derive(Clone, Copy)]
struct Format {
    pub(super) id: u32,
    primary: usize,
    secondary: usize,
    metadata: usize,
    groups: usize,
}

pub(super) fn uses_planes(m: Matrix<'_>, rows: usize) -> bool {
    m.kind() != Kind::BF16 && Format::for_tensor(m.kind(), rows != m.rows(), false).is_some()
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
            (Kind::BF16, false, false) => (41, 64, 0, 4, 8),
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
            "incomplete GGUF tile"
        );
        let groups = rows
            .checked_mul(cols / 32)
            .context("GGUF plane size overflow")?;
        let second = groups
            .checked_mul(self.primary)
            .context("GGUF code size overflow")?;
        let meta = groups
            .checked_mul(self.primary + self.secondary)
            .context("GGUF code size overflow")?;
        let bytes = (groups / self.groups)
            .checked_mul(self.metadata)
            .and_then(|v| meta.checked_add(v))
            .context("GGUF metadata overflow")?;
        ensure!(
            bytes <= u32::MAX as usize,
            "GGUF planes exceed 32-bit indices"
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
    pub(in crate::text) fn supports_gguf_tiles(&self) -> bool {
        // MatmulLanePairs is specific to Apple9. Apple10 also advertises
        // Apple9 compatibility, but uses the quad layout in these kernels.
        let device = &self.metal.device;
        objc2::available!(macos = 26.0)
            && device.supportsFamily(MTLGPUFamily::Metal4)
            && device.supportsFamily(MTLGPUFamily::Apple9)
            && !device.supportsFamily(MTLGPUFamily::Apple10)
    }

    pub(super) fn enable_tiles(&mut self, source: &str, names: &[&'static str]) -> Result<()> {
        ensure!(
            self.activations == Activations::Bf16,
            "packed GGUF kernels require BF16 inputs"
        );
        autoreleasepool(|_| -> Result<()> {
            let opts = MTLCompileOptions::new();
            opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
            let library = self
                .metal
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&opts))
                .map_err(|e| anyhow!("compiling GGUF projection kernels: {e:?}"))?;
            for &name in PROJECTION_KERNELS.iter().chain(names) {
                self.kernels
                    .insert(name, compile(&self.metal.device, &library, name)?);
            }
            Ok(())
        })?;
        self.tiles = Some(Scratch {
            table: self.metal.allocate(8 * MAX_INPUT * 2)?,
            sums: self.floats(MAX_INPUT / 32 * 8 * 3)?,
            partials: self.floats(8 * PARTIAL_COLUMNS)?,
            counters: self.metal.upload(&[0u32; 2 * SPLIT_WIDTH / 64])?,
            // At most one partial tile per expert. Full prefill tiles
            // have at least 32 rows. Decode has at most 65 active experts.
            tiles: self.floats(3 * (257 + 9 * MAX_PROMPT / 32))?,
            reverse: self.floats(9 * MAX_PROMPT)?,
            grid: self.floats(12 + 65 * 37)?,
        });
        Ok(())
    }

    pub(in crate::text) fn pack_tiles(
        &self,
        m: Matrix<'_>,
        rows: usize,
        mapped: Option<(Buffer, usize)>,
        draft: bool,
    ) -> Result<Linear> {
        let expert = m.rows() != rows;
        let format = Format::for_tensor(m.kind(), expert && self.inkling, draft)
            .context("unexpected GGUF projection format")?;
        if self.inkling {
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
        } else if expert {
            ensure!(
                m.rows() == rows * 256
                    && matches!(
                        (m.kind(), m.cols(), rows),
                        (Kind::Q4K | Kind::Q5K, 2048, 512) | (Kind::Q5K | Kind::Q6K, 512, 2048)
                    ),
                "invalid Qwen4 expert shape"
            );
        } else {
            ensure!(
                m.cols() <= MAX_INPUT
                    && m.cols().is_multiple_of(256)
                    && matches!(m.kind(), Kind::Q8_0 | Kind::Q6K | Kind::BF16),
                "invalid Qwen4 packed projection"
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
                    "invalid mapped GGUF expert range"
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
            ensure!(flag[0].to_bits() == 0, "nonfinite GGUF draft projection");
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
        if draft {
            self.track_draft_weight(&data);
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

// Return the number of 48-row groups and the total group count.
// Each remaining group has 32 rows, including any final padding.
pub(super) fn prompt_groups(n: usize) -> (usize, usize) {
    let fragments = n.div_ceil(16).max(2);
    let short = (3 - fragments % 3) % 3;
    let whole = (fragments - 2 * short) / 3;
    (whole, whole + short)
}

impl Pass<'_> {
    pub(super) fn packed_projection(
        &self,
        w: &Linear,
        layout: Planes,
        x: &Buffer,
        y: &Buffer,
        start: usize,
        n: usize,
    ) {
        let scratch = self.gpu.tiles.as_ref().expect("GGUF projection scratch");
        let (sg, tile) = match w.kind {
            Kind::Q8_0 => ("ink_sg_q80", "ink_matrix_q80"),
            Kind::Q4K => ("ink_sg_q4k", "ink_matrix_q4k"),
            Kind::Q5K => ("ink_sg_q5k", "ink_matrix_q5k"),
            Kind::Q6K => ("ink_sg_q6k", "ink_matrix_q6k"),
            Kind::Iq3Xxs => ("ink_sg_iq3xxs", "ink_matrix_iq3xxs"),
            Kind::Iq4Xs => ("ink_sg_iq4xs", "ink_matrix_iq4xs"),
            Kind::BF16 if layout.format == 41 => ("ink_sg_bf16", "ink_matrix_bf16"),
            Kind::BF16 => ("ink_sg_af4g64", "ink_matrix_af4g64"),
            _ => unreachable!("expert matrix used as a dense projection"),
        };
        let blocks = w.rows as usize / 64;
        // The vocabulary head reads just the last prompt row, with
        // no padding after it. Keep its reduction identical to decode.
        let head =
            w.kind == Kind::Iq4Xs || (!self.gpu.inkling && w.rows as usize == super::super::VOCAB);
        if self.phase == Phase::Prefill && !(head && n <= 8) {
            // Gguf.h partitions 16-row fragments into the fewest groups
            // of three (48 rows) and two (32). Each group walks one
            // column tile alongside a neighbor to reuse the same planes.
            let (whole, groups) = prompt_groups(n);
            let padded = whole * 48 + (groups - whole) * 32;
            assert!((start + padded) * w.cols as usize <= x.length() / 2);
            self.grid(
                tile,
                (blocks * groups, 1),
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
        self.project_table(w, y, layout, sg, n);
    }

    pub(in crate::text) fn qwen_table(&self) -> &Buffer {
        &self.gpu.tiles.as_ref().expect("Qwen4 register table").table
    }

    // HC, attention reduction and the GDN gate produce the transposed Q8
    // input while their values are still in registers.
    pub(in crate::text) fn qwen_project(&self, w: &Linear, y: &Buffer) {
        assert!(self.uses_qwen_tiles() && self.decoding() && self.n <= 8 && w.kind == Kind::Q8_0);
        assert!(y.length() / 4 >= self.n * w.rows as usize);
        self.project_table(w, y, w.planes.expect("packed Q8_0"), "ink_sg_q80", self.n);
    }

    fn project_table(&self, w: &Linear, y: &Buffer, layout: Planes, sg: &str, n: usize) {
        let scratch = self.gpu.tiles.as_ref().expect("GGUF projection scratch");
        let blocks = w.rows as usize / 64;
        // One Apple9 lane: match the Qwen target and draft kernels'
        // reduction widths, including the skinny 8192 -> 256 projection.
        let mut splits = if self.uses_qwen_tiles() {
            match (w.cols, w.rows) {
                (8192, 256) => 16,
                (10240, 2048) | (_, 0..=576) => 8,
                (4096 | 6144, 2048) => 4,
                (256, 8192) => 1,
                (_, rows) if rows as usize == super::super::VOCAB => 1,
                _ => 2,
            }
        } else {
            match w.rows {
                0..=576 => 8,
                577..=1024 => 4,
                2048 | 2304 if w.kind == Kind::BF16 && w.cols > 2304 => 4,
                1025..=6912 => 2,
                _ => 1,
            }
        };
        while splits > 1 && w.cols as usize / 256 < splits {
            splits /= 2;
        }
        assert!(
            splits == 1
                || (w.rows as usize <= 2 * SPLIT_WIDTH
                    && w.rows as usize * splits <= PARTIAL_COLUMNS)
        );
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
        self.joint_inner(x, outputs, false);
    }

    pub(in crate::text) fn target_qkv(&self, x: &Buffer, outputs: &[(&Linear, &Buffer)]) {
        self.joint_inner(x, outputs, self.uses_qwen_tiles() && self.decoding());
    }

    fn joint_inner(&self, x: &Buffer, outputs: &[(&Linear, &Buffer)], ready: bool) {
        let fallback = || {
            for &(w, y) in outputs {
                self.mul(w, x, y);
            }
        };
        let Some(s) = self.gpu.tiles.as_ref() else {
            return fallback();
        };
        let prompt = self.phase == Phase::Prefill && self.uses_qwen_tiles();
        if !((self.decoding() && self.n <= 8) || prompt) || !(2..=3).contains(&outputs.len()) {
            return fallback();
        }
        let cols = if self.gpu.inkling { 2304 } else { 2048 };
        let mut params = [0u32; 14];
        let mut total = 0usize;
        let mut formats = 0u32;
        for (i, &(w, y)) in outputs.iter().enumerate() {
            let Some(planes) = w.planes else {
                return fallback();
            };
            if w.cols != cols || planes.format >= 32 || w.kind == Kind::Iq4Xs {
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
        assert!(x.length() / 2 >= self.n * cols as usize);
        let (a, ya) = outputs[0];
        let (b, yb) = outputs[1];
        let (c, yc) = outputs.get(2).copied().unwrap_or((b, yb));
        if prompt {
            let (whole, groups) = prompt_groups(self.n);
            let padded = whole * 48 + (groups - whole) * 32;
            assert!(x.length() / 2 >= padded * cols as usize);
            let name = match formats {
                v if v == 1 << 6 => "qwen_prompt_q80",
                v if v == 1 << 26 => "qwen_prompt_af4g64",
                _ => return fallback(),
            };
            params[0] = whole as u32;
            params[1] = self.n as u32;
            self.grid(
                name,
                (total / 64 * groups, 1),
                2,
                &[x, &a.data, &b.data, &c.data, ya, yb, yc],
                &params,
            );
            return;
        }
        let splits = if self.uses_qwen_tiles() {
            if total <= 512 {
                8
            } else {
                2
            }
        } else if total <= 2048 {
            4
        } else {
            2
        };
        if total > 2 * SPLIT_WIDTH || total * splits > PARTIAL_COLUMNS {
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
        if !ready {
            self.grid(
                "ink_prepare",
                (cols as usize / 32, 1),
                4,
                &[x, &s.table, &s.sums],
                &[cols, 0, self.n as u32],
            );
        } else {
            assert_eq!(formats, 1 << 6);
        }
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
}
