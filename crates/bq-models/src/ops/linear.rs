// SPDX-License-Identifier: Apache-2.0
// Rust implementation of the Splash 1.9.3 LinearGguf tile selection and ABI.
mod activations;
mod trellis;
use crate::{
    abi::*,
    gpu::{Buf, Compute, Gpu, Kernel},
    weights::{Mode, Weight, FORMATS},
};
use activations::Precision;
use anyhow::{ensure, Context, Result};
pub(super) use trellis::rotation;

#[derive(Clone, Copy)]
pub(crate) enum Epilogue<'a> {
    Plain,
    Residual(&'a Buf),
    Gate(&'a Buf),
    F32,
    Low,
    Mix(&'a Buf),
    Square,
}
impl<'a> Epilogue<'a> {
    fn code(self) -> u32 {
        match self {
            Self::Residual(_) => 1,
            Self::Gate(_) => 2,
            Self::F32 => 3,
            Self::Square => 4,
            _ => 0,
        }
    }
    pub(super) fn suffix(self) -> &'static str {
        match self {
            Self::Plain => "a",
            Self::Residual(_) => "r",
            Self::Gate(_) => "g",
            Self::F32 => "a_f32",
            Self::Low => "l",
            Self::Mix(_) => "u",
            Self::Square => "c",
        }
    }
    pub(super) fn aux(self, out: &'a Buf) -> &'a Buf {
        match self {
            Self::Residual(b) | Self::Gate(b) | Self::Mix(b) => b,
            _ => out,
        }
    }
}

#[derive(Clone, Copy)]
struct Segment<'a> {
    w: &'a Weight,
    offset: usize,
}
impl Segment<'_> {
    fn end(&self) -> usize {
        self.offset + self.w.rows
    }
}

// Partitions are powers of two. No split may start inside a quantization
// unit. In particular, a staged split must start at an even 32-input step.
fn tier_splits(tiles: usize, k: usize, cores: usize, staged: bool) -> usize {
    let mut splits = 1;
    let step = if staged { 2 } else { 1 };
    while (k / 32).is_multiple_of(2 * splits * step) {
        let grid = tiles * splits;
        let inputs = k / (2 * splits);
        let base = splits < 8
            && ((grid < 4 * cores && inputs >= 256) || (grid < 32 * cores && inputs >= 1024));
        if base || (!staged && splits < 16 && grid < 3 * cores && inputs >= 512) {
            splits *= 2;
        } else {
            break;
        }
    }
    splits
}

fn column_splits(segments: &[Segment<'_>], out: usize, cores: usize) -> usize {
    let bits = segments
        .iter()
        .map(|s| {
            let f = FORMATS[s.w.format as usize];
            f.bytes * 128 / f.block
        })
        .min()
        .unwrap();
    let k = segments[0].w.cols;
    let mut splits = 1;
    while splits < 8
        && out / 32 * bits * splits < 72 * cores
        && k / (2 * splits) >= 512
        && (k / 32).is_multiple_of(2 * splits)
    {
        splits *= 2;
    }
    splits
}

fn staged_groups(n: usize) -> (usize, usize) {
    let mut best = (usize::MAX, usize::MAX);
    let mut choice = (0, 0);
    for groups in n.div_ceil(64).. {
        let height = n.div_ceil(groups).next_multiple_of(8);
        if choice.0 != 0 && height < 24 {
            break;
        }
        let score = (height * groups, groups * if height == 64 { 2 } else { 1 });
        if score < best {
            best = score;
            choice = (height, groups);
        }
    }
    choice
}

pub(crate) fn prefill_groups(n: usize, cols: usize, cores: usize) -> (usize, usize) {
    let fragments = n.div_ceil(16).max(2);
    let short = (3 - fragments % 3) % 3;
    let whole = (fragments - 2 * short) / 3;
    if cols / 64 * (whole + short) < 6 * cores {
        (0, n.div_ceil(32))
    } else {
        (whole, whole + short)
    }
}

fn formats(segments: &[Segment<'_>]) -> [u32; 3] {
    let mut ids = [u32::MAX; 3];
    for (dst, s) in ids.iter_mut().zip(segments) {
        *dst = s.w.format;
    }
    ids.sort_unstable();
    if ids[1] == ids[0] {
        ids[1] = ids[2];
    }
    if ids[1] == u32::MAX {
        ids[1] = ids[0];
    }
    if ids[2] == u32::MAX {
        ids[2] = ids[1];
    }
    ids
}

/// Reusable scratch shared by target, draft, and head projections. Rows are
/// rounded only in storage. The live row count is always passed to the kernel.
pub(crate) struct Linear {
    pub(super) adapter: Option<super::lora::Scratch>,
    pub(crate) decoding: std::cell::Cell<bool>,
    rotated: Option<Buf>,
    pub table: Buf,
    pub sums: Buf,
    partials: Buf,
    counters: Buf,
    pub cores: usize,
    pub quads: bool,
    apple11: bool,
    precision: Precision,
    active: std::cell::Cell<bool>,
}

impl Linear {
    pub fn new(gpu: &Gpu, max_input: usize) -> Result<Self> {
        let width = max_input.max(10240);
        Ok(Self {
            adapter: None,
            decoding: Default::default(),
            rotated: None,
            table: gpu.alloc(width * 32 * 2)?,
            sums: gpu.alloc(width * 32 * 3 / 8)?,
            partials: gpu.alloc(24 << 20)?,
            counters: gpu.alloc(64 << 10)?,
            cores: gpu.cores,
            quads: gpu.apple10,
            apple11: gpu.apple11,
            precision: Precision::Bfloat,
            active: Default::default(),
        })
    }

    pub fn prepare_rotation(&mut self, gpu: &Gpu, width: usize) -> Result<()> {
        self.rotated = Some(gpu.alloc(crate::state::CHUNK * width * 2)?);
        Ok(())
    }

    pub fn table_input(&self, w: &Weight, n: usize) -> bool {
        !self.quads
            && w.mode != Mode::Trellis
            && !w.is_float()
            && (3..=32).contains(&n)
            && !matches!(w.format, 9..=14 | 42 | 47)
            && (w.format != 8 || n <= 8)
            && (FORMATS[w.format as usize].groups == 1 || w.cols.is_multiple_of(256))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn norm(
        &self,
        p: &mut Compute<'_>,
        n: usize,
        x: &Buf,
        w: &Weight,
        y: &Buf,
        table: bool,
        epsilon: f32,
    ) -> Result<()> {
        let k = w.rows * w.cols;
        let suffix = if w.mode == Mode::F32 { "_f32" } else { "" };
        let eps = match epsilon {
            1e-5 => "_e5",
            1e-8 => "_e8",
            _ => "",
        };
        if table {
            p.call(
                format!("norm_rms_table16_decode{eps}{suffix}").as_str(),
                n,
                256,
                &[x, w, y, &self.table, &self.sums],
                &(k as u32),
            )
        } else if n <= 64 && k <= 2048 && eps.is_empty() {
            p.call(
                format!("norm_rms_staged{suffix}").as_str(),
                n,
                1024,
                &[x, w, y],
                &(k as u32),
            )
        } else {
            p.call(
                format!("norm_rms{eps}{suffix}").as_str(),
                n,
                256,
                &[x, w, y],
                &(k as u32),
            )
        }
    }

    pub fn embed(
        p: &mut Compute<'_>,
        w: &Weight,
        tokens: &Buf,
        output: &Buf,
        rows: usize,
    ) -> Result<()> {
        let params = GgufEmbedParams {
            rows: rows as u32,
            vocabulary: w.rows as u32,
            hidden: w.cols as u32,
        };
        if let Some(signs) = &w.signs {
            return p.call(
                "gguf_embed_rotated_pq20",
                (w.cols / crate::weights::prism::BLOCK, rows),
                256,
                &[tokens, w, signs, output],
                &params,
            );
        }
        p.call(
            format!("gguf_embed_{}", w.suffix()).as_str(),
            (w.cols * rows).div_ceil(256),
            256,
            &[tokens, w, output],
            &params,
        )
    }

    pub fn mul(&self, p: &mut Compute<'_>, n: usize, x: &Buf, w: &Weight, y: &Buf) -> Result<()> {
        self.one(p, n, x, w, y, Epilogue::Plain, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn one(
        &self,
        p: &mut Compute<'_>,
        n: usize,
        x: &Buf,
        w: &Weight,
        y: &Buf,
        ep: Epilogue<'_>,
        prepared: bool,
    ) -> Result<()> {
        self.project(p, n, x, &[(w, 0)], y, w.rows, ep, prepared)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn project(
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
        if self.adapter.is_some() && weights.iter().any(|(w, _)| w.update.is_some()) {
            return self.adapted(p, n, x, weights, y, stride, ep, prepared);
        }
        self.base(p, n, x, weights, y, stride, ep, prepared)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn base(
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
            (1..=2048).contains(&n) && !weights.is_empty(),
            "empty or oversized projection"
        );
        let width = weights[0].0.cols;
        let mut quant = [Segment {
            w: weights[0].0,
            offset: 0,
        }; 3];
        let mut count = 0;
        for &(w, offset) in weights {
            let part = Segment { w, offset };
            ensure!(
                w.cols == width && part.end() <= stride,
                "inconsistent projection geometry"
            );
            if w.mode == Mode::Trellis {
                self.trellis(p, n, x, part, y, stride, ep)?;
            } else if w.is_float() {
                ensure!(
                    matches!(ep, Epilogue::Plain | Epilogue::F32),
                    "float projection does not accept this epilogue"
                );
                self.float(p, n, x, w, y, stride, offset, matches!(ep, Epilogue::F32))?;
            } else {
                ensure!(
                    count < 3 && w.rows % 64 == 0,
                    "invalid quantized projection"
                );
                quant[count] = part;
                count += 1;
            }
        }
        if count == 0 {
            return Ok(());
        }
        let segments = &quant[..count];
        // Float segments above always read x directly. Only packed rows
        // use the shared rotated input, including fused Q/K/V segments.
        let (x, prepared) = if let Some(signs) = &segments[0].w.signs {
            let rotated = self
                .rotated
                .as_ref()
                .context("missing Prism rotation workspace")?;
            ensure!(
                width.is_multiple_of(crate::weights::prism::BLOCK)
                    && n * width * 2 <= rotated.len
                    && signs.len == width,
                "invalid Prism projection"
            );
            p.call(
                "gguf_rotate",
                (width / crate::weights::prism::BLOCK, n),
                256,
                &[x, signs, rotated],
                &GgufRotationParams {
                    width: width as u32,
                },
            )?;
            (rotated, false)
        } else {
            (x, prepared)
        };
        let table = segments.iter().all(|s| self.table_input(s.w, n))
            || (!self.quads && (3..=32).contains(&n) && count > 1 && matches!(ep, Epilogue::Plain));
        let task = Task {
            n,
            k: width,
            stride,
            plan_cols: stride,
            segments,
            x,
            y,
            ep,
            linear: self,
        };
        if task.use_int8() {
            return task.int8(p);
        }
        if n <= 2 && !matches!(ep, Epilogue::Gate(_)) {
            return task.column(p);
        }
        if n > 192 || matches!(ep, Epilogue::Mix(_)) || (self.quads && n > 64) {
            return task.prefill(p);
        }
        if self.quads {
            return task.matrix(p);
        }
        task.decode(p, table, prepared)
    }

    /// Project equal-format K and V side by side. Both halves must use
    /// the reduction tree selected for one half, even in a fused dispatch.
    pub fn pair(
        &self,
        p: &mut Compute<'_>,
        n: usize,
        x: &Buf,
        first: &Weight,
        second: &Weight,
        y: &Buf,
    ) -> Result<()> {
        ensure!(
            first.cols == second.cols
                && first.rows == second.rows
                && first.format == second.format
                && !first.is_float()
                && !second.is_float(),
            "invalid projection pair"
        );
        let segments = [
            Segment {
                w: first,
                offset: 0,
            },
            Segment {
                w: second,
                offset: first.rows,
            },
        ];
        let task = Task {
            n,
            k: first.cols,
            stride: first.rows * 2,
            plan_cols: first.rows,
            segments: &segments,
            x,
            y,
            ep: Epilogue::Plain,
            linear: self,
        };
        if task.use_int8() {
            return task.int8(p);
        }
        if n <= 2 {
            return task.column(p);
        }
        if n > 192 || self.quads && n > 64 {
            return task.prefill(p);
        }
        if self.quads {
            return task.matrix(p);
        }
        task.decode(p, self.table_input(first, n), false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn float(
        &self,
        p: &mut Compute<'_>,
        n: usize,
        x: &Buf,
        w: &Weight,
        y: &Buf,
        stride: usize,
        offset: usize,
        wide: bool,
    ) -> Result<()> {
        let suffix = if wide { "f32" } else { "bf16" };
        let format = if w.mode == Mode::Bf16 { "bf16" } else { "f32" };
        let name = format!("gguf_float_{format}_{suffix}");
        p.call(
            name.as_str(),
            (w.rows.div_ceil(8), n.div_ceil(32)),
            256,
            &[x, w, y, w, y],
            &GgufFloatParams {
                rows: n as u32,
                input_size: w.cols as u32,
                output_size: [w.rows as u32, 0],
                out_stride: [stride as u32, 0],
                out_offset: [offset as u32, 0],
                rows_first: 0,
            },
        )
    }
}

struct Task<'a> {
    n: usize,
    k: usize,
    stride: usize,
    plan_cols: usize,
    segments: &'a [Segment<'a>],
    x: &'a Buf,
    y: &'a Buf,
    ep: Epilogue<'a>,
    linear: &'a Linear,
}

impl<'a> Task<'a> {
    fn column_params(&self, s: &Segment<'_>, splits: usize) -> GgufColumnParams {
        GgufColumnParams {
            rows: self.n as u32,
            input_size: self.k as u32,
            out_stride: self.stride as u32,
            out_offset: s.offset as u32,
            format: s.w.format,
            splits: splits as u32,
        }
    }
    fn planes(segments: &[Segment<'a>]) -> [&'a Buf; 9] {
        std::array::from_fn(|i| segments[(i / 3).min(segments.len() - 1)].w.planes()[i % 3])
    }
    fn segments(&self, segments: &[Segment<'a>]) -> GgufPrefillSegmentsParams {
        let mut args = GgufPrefillSegmentsParams {
            input_size: self.k as u32,
            rows: self.n as u32,
            out_stride: self.stride as u32,
            ..Default::default()
        };
        for (i, s) in segments.iter().enumerate() {
            args.cols[i] = s.w.rows as u32;
            args.offset[i] = s.offset as u32;
        }
        args
    }
    fn columns(&self) -> usize {
        self.segments.iter().map(|s| s.w.rows).sum()
    }
    fn fmt(&self) -> [u32; 3] {
        std::array::from_fn(|i| self.segments.get(i).map_or(0, |s| s.w.format))
    }
    fn partials(&self, splits: usize, rows: usize) -> Result<(&Buf, &Buf)> {
        if splits == 1 {
            return Ok((self.y, self.y));
        }
        let l = self.linear;
        ensure!(
            rows * self.stride * 4 * splits <= l.partials.len
                && self.stride.div_ceil(32) * 4 * rows.div_ceil(8) <= l.counters.len,
            "linear partials exceed scratch capacity"
        );
        Ok((&l.partials, &l.counters))
    }
    fn column(&self, p: &mut Compute<'_>) -> Result<()> {
        let splits = column_splits(self.segments, self.plan_cols, self.linear.cores);
        let (partials, counters) = self.partials(splits, self.n)?;
        let constants = formats(self.segments);
        if self.segments.len() > 1 && matches!(self.ep, Epilogue::Plain) {
            let s = self.segments(self.segments);
            let args = GgufColumnFusedParams {
                rows: s.rows,
                input_size: s.input_size,
                out_stride: s.out_stride,
                cols: s.cols,
                fmt: self.fmt(),
                offset: s.offset,
                splits: splits as u32,
            };
            let [a, b, c, d, e, f, g, h, i] = Self::planes(self.segments);
            return p.call(
                Kernel::from("gguf_column_fused").constants(&constants),
                (self.columns() / 32, splits),
                256,
                &[
                    self.x, a, b, c, d, e, f, g, h, i, self.y, partials, counters,
                ],
                &args,
            );
        }
        let name = format!("gguf_column_{}", self.ep.suffix());
        for s in self.segments {
            let [a, b, c] = s.w.planes();
            let constants = [s.w.format; 3];
            let kernel = Kernel::from(name.as_str()).constants(&constants);
            let args = self.column_params(s, splits);
            match self.ep {
                Epilogue::Mix(r) => p.call(
                    kernel,
                    s.w.rows / 128,
                    256,
                    &[self.x, a, b, c, self.y, r],
                    &args,
                )?,
                Epilogue::Residual(r) => p.call(
                    kernel,
                    (s.w.rows / 32, splits),
                    256,
                    &[self.x, a, b, c, self.y, r, partials, counters],
                    &args,
                )?,
                _ => p.call(
                    kernel,
                    (s.w.rows / 32, splits),
                    256,
                    &[self.x, a, b, c, self.y, partials, counters],
                    &args,
                )?,
            }
        }
        Ok(())
    }

    fn prefill(&self, p: &mut Compute<'_>) -> Result<()> {
        for (i, part) in self.segments.iter().enumerate() {
            if self.segments[..i]
                .iter()
                .any(|s| s.w.format == part.w.format)
            {
                continue;
            }
            let mut group = [*part; 3];
            let mut len = 0;
            let mut columns = 0;
            for &s in self.segments {
                if s.w.format == part.w.format {
                    group[len] = s;
                    len += 1;
                    columns += s.w.rows;
                }
            }
            let group = &group[..len];
            let (whole, groups) = prefill_groups(self.n, columns, self.linear.cores);
            let whole_groups = whole as u32;
            let walk = groups.min(2) as u32;
            let name = format!("gguf_prefill_{}_{}", part.w.suffix(), self.ep.suffix());
            let grid = columns / 64 * groups;
            if let Epilogue::Mix(norm) = self.ep {
                let [a, b, c] = part.w.planes();
                let params = GgufPrefillMixParams {
                    column: self.column_params(part, 1),
                    whole_groups,
                    walk,
                };
                p.call(
                    name.as_str(),
                    grid,
                    64,
                    &[self.x, a, b, c, self.y, norm],
                    &params,
                )?;
            } else {
                let [a, b, c, d, e, f, g, h, i] = Self::planes(group);
                let params = GgufPrefillParams {
                    segments: self.segments(group),
                    whole_groups,
                    walk,
                    plane_input_size: self.k as u32,
                };
                p.call(
                    name.as_str(),
                    grid,
                    64,
                    &[
                        self.x,
                        a,
                        b,
                        c,
                        d,
                        e,
                        f,
                        g,
                        h,
                        i,
                        self.y,
                        self.ep.aux(self.y),
                    ],
                    &params,
                )?;
            }
        }
        Ok(())
    }

    fn decode(&self, p: &mut Compute<'_>, table: bool, prepared: bool) -> Result<()> {
        let l = self.linear;
        let (height, groups) = if table {
            (8, self.n.div_ceil(8))
        } else {
            staged_groups(self.n)
        };
        let counted = if table {
            1
        } else {
            groups * if height == 64 { 2 } else { 1 }
        };
        let splits = tier_splits(self.plan_cols / 64 * counted, self.k, l.cores, !table);
        if !table
            && splits == 1
            && self.n > 128
            && self.n.next_multiple_of(32) <= height * groups
            && prefill_groups(self.n, self.stride, l.cores).0 > 0
        {
            return self.prefill(p);
        }
        let (partials, counters) = self.partials(splits, height * groups)?;
        let fused = self.segments.len() > 1 && matches!(self.ep, Epilogue::Plain);
        let mut constants = [0u32; 11];
        if fused {
            constants[..3].copy_from_slice(&formats(self.segments));
        } else {
            constants[4] = self.ep.code();
        }
        let mut buffers = Vec::with_capacity(14);
        let tile;
        let (threads, columns, z, len) = if table {
            if !prepared {
                p.call(
                    "decode_linear_gguf_prepare",
                    (self.k / 32, groups),
                    128,
                    &[self.x, &l.table, &l.sums],
                    &(self.k as u32),
                )?;
            }
            buffers.extend([&l.table, &l.sums]);
            tile = format!("sg_{{}}_l{groups}");
            (128, 64, 1, if fused { 3 } else { 5 })
        } else {
            let simd = height.div_ceil(40);
            constants[9] = u32::from(splits > 1);
            constants[10] = height as u32;
            tile = format!("{{}}_s{simd}");
            buffers.push(self.x);
            (32 * simd, 32, groups, 11)
        };
        let constants = &constants[..len];
        if fused {
            let s = self.segments(self.segments);
            let args = GgufDecodeFusedParams {
                input_size: s.input_size,
                splits: splits as u32,
                out_stride: s.out_stride,
                cols: s.cols,
                fmt: self.fmt(),
                offset: s.offset,
            };
            let name = format!("gguf_decode_{}", tile.replace("{}", "fused"));
            buffers.extend(Self::planes(self.segments));
            buffers.extend([self.y, partials, counters]);
            p.call(
                Kernel::from(name.as_str()).constants(constants),
                (self.columns() / columns, splits, z),
                threads,
                &buffers,
                &args,
            )?;
        } else {
            let base = buffers.len();
            for s in self.segments {
                let name = format!("gguf_decode_{}", tile.replace("{}", s.w.suffix()));
                buffers.truncate(base);
                buffers.extend(s.w.planes());
                buffers.extend([self.y, partials, counters, self.ep.aux(self.y)]);
                let args = GgufDecodeParams {
                    input_size: self.k as u32,
                    splits: splits as u32,
                    out_stride: self.stride as u32,
                    out_offset: s.offset as u32,
                };
                p.call(
                    Kernel::from(name.as_str()).constants(constants),
                    (s.w.rows / columns, splits, z),
                    threads,
                    &buffers,
                    &args,
                )?;
            }
        }
        Ok(())
    }

    fn matrix(&self, p: &mut Compute<'_>) -> Result<()> {
        let (groups, rows) = if self.n <= 16 {
            (1, 16)
        } else {
            (self.n.div_ceil(32), 32)
        };
        let tile = if groups == 1 {
            format!("m{rows}")
        } else {
            format!("w{rows}")
        };
        for s in self.segments {
            let name = format!("gguf_matrix_{}_{tile}", self.ep.suffix());
            let [a, b, c] = s.w.planes();
            let args = GgufMatrixParams {
                column: self.column_params(s, 1),
                walk: 0,
            };
            let mut buffers = vec![self.x, a, b, c, self.y];
            if matches!(self.ep, Epilogue::Residual(_) | Epilogue::Gate(_)) {
                buffers.push(self.ep.aux(self.y));
            }
            buffers.extend([self.y, self.y]);
            p.call(
                Kernel::from(name.as_str()).constants(&[s.w.format; 3]),
                s.w.rows / 32 * groups,
                256,
                &buffers,
                &args,
            )?;
        }
        Ok(())
    }
}
