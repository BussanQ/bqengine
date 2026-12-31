// SPDX-License-Identifier: Apache-2.0
// Based on Splash 1.9.3 KernelSelection and LinearGguf.
//! Integer input tiles are a target-only optimization on Apple10 and
//! later. Keep the draft and unsupported projections at native precision.
use super::{Epilogue, Linear, Task};
use crate::{
    abi::*,
    gpu::{Compute, Gpu, Kernel},
    state::CHUNK,
};
use anyhow::{ensure, Result};
use bq_core::Family;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Precision {
    Bfloat,
    Prefill,
    EveryStep,
}

impl Precision {
    fn select(family: Family, quads: bool, option: u8) -> Self {
        if !quads || option == 1 || option == 0 && family == Family::Inkling {
            Self::Bfloat
        } else if option == 3 || family == Family::Muse {
            Self::EveryStep
        } else {
            Self::Prefill
        }
    }
}

impl Linear {
    pub fn configure(&mut self, gpu: &Gpu, family: Family, option: u8) -> Result<()> {
        self.precision = Precision::select(family, self.quads, option);
        if self.precision != Precision::Bfloat {
            let k = self.table.len / (32 * 2);
            self.table = gpu.alloc(k * CHUNK)?;
            self.sums = gpu.alloc(CHUNK * (k * 3 / 16 + k.div_ceil(512) * 4))?;
        }
        Ok(())
    }

    pub fn target<T>(&self, decode: bool, run: impl FnOnce() -> Result<T>) -> Result<T> {
        self.decoding.set(decode);
        self.active.set(self.precision != Precision::Bfloat);
        let result = run();
        self.active.set(false);
        result
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Plane,
    Byte,
    Byte64,
    Lookup,
}
impl Layout {
    fn for_format(id: u32, apple11: bool, k: usize) -> Option<Self> {
        // QuantFormat.h defines which weight codes can enter an int8
        // product without another rounding of the weight.
        match id {
            26 | 29 => Some(Self::Plane),
            6 => Some(Self::Byte),
            35 => Some(Self::Byte64),
            0..=3 | 7 | 9 | 10 if k % 256 == 0 => Some(Self::Lookup),
            11 | 12 | 37 if apple11 && k % 256 == 0 => Some(Self::Lookup),
            _ => None,
        }
    }
    fn stack(
        self,
        tiles: usize,
        apple11: bool,
        cores: usize,
        n: usize,
        k: usize,
    ) -> (usize, usize) {
        let rows = match self {
            Self::Lookup => tiles.div_ceil(tiles.div_ceil(8)),
            Self::Byte | Self::Byte64 => tiles.div_ceil(tiles.div_ceil(4)),
            Self::Plane
                if (n / 32 >= 12 * cores || n * k >= (4 << 20) * cores)
                    && matches!(tiles, 3 | 5 | 7) =>
            {
                tiles
            }
            Self::Plane if apple11 && k > 2048 && tiles % 2 == 0 => 2,
            Self::Plane => 1,
        };
        let across =
            if matches!(self, Self::Byte | Self::Byte64) || self == Self::Plane && rows == 1 {
                2
            } else {
                1
            };
        (rows, across)
    }
}

impl Task<'_> {
    pub(super) fn use_int8(&self) -> bool {
        let l = self.linear;
        if !l.active.get()
            || self.k.min(self.plan_cols) < 512
            || matches!(self.ep, Epilogue::Low | Epilogue::Mix(_))
        {
            return false;
        }
        let mut plane = true;
        let mut lookup = false;
        for s in self.segments {
            let Some(mode) = Layout::for_format(s.w.format, l.apple11, self.k) else {
                return false;
            };
            plane &= mode == Layout::Plane;
            lookup |= mode == Layout::Lookup;
        }
        plane && l.precision == Precision::EveryStep
            || !l.decoding.get()
                && self.n > 64
                && (!lookup || self.plan_cols / 32 * self.n.div_ceil(32) >= 24 * l.cores)
    }

    pub(super) fn int8(&self, p: &mut Compute<'_>) -> Result<()> {
        let l = self.linear;
        let tiles = self.n.div_ceil(32);
        let matrix = self.n <= 32;
        let storage = if self.n <= 16 { 16 } else { tiles * 32 };
        ensure!(
            storage * self.k <= l.table.len,
            "int8 linear workspace exceeded"
        );
        let mut held = None;
        for (j, part) in self.segments.iter().enumerate() {
            if self.segments[..j]
                .iter()
                .any(|s| s.w.format == part.w.format)
            {
                continue;
            }
            let layout = Layout::for_format(part.w.format, l.apple11, self.k).unwrap();
            if held != Some(layout) {
                let (kernel, height, scale) = match layout {
                    Layout::Plane => ("gguf_prefill_int8_quantize", 4, 2),
                    Layout::Byte64 => ("gguf_prefill_int8_quantize_tiles", 32, 64),
                    _ => ("gguf_prefill_int8_quantize_tiles", 32, 32),
                };
                p.call(
                    kernel,
                    (self.k.div_ceil(1024), self.n.div_ceil(height)),
                    256,
                    &[self.x, &l.table, &l.sums],
                    &GgufPrefillInt8QuantizeParams {
                        input_size: self.k as u32,
                        rows: self.n as u32,
                        storage_rows: storage as u32,
                        scale_inputs: scale,
                    },
                )?;
                held = Some(layout);
            }
            let group = self
                .segments
                .iter()
                .filter(|s| s.w.format == part.w.format)
                .copied()
                .collect::<Vec<_>>();
            let cols = group.iter().map(|s| s.w.rows).sum::<usize>();
            let [a, b, c, d, e, f, g, h, i] = Self::planes(&group);
            let buffers = [
                &l.table,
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
                &l.sums,
            ];
            let mut args = GgufPrefillInt8Params {
                segments: self.segments(&group),
                storage_rows: storage as u32,
                plane_input_size: self.k as u32,
                walk: 0,
                stack: 0,
            };
            let fmt = part.w.suffix();
            let ep = self.ep.suffix();
            if matrix {
                let rows = if l.apple11 { 16 } else { storage };
                let name = format!("gguf_matrix_int8_{fmt}_{ep}_m{rows}");
                p.call(
                    name.as_str(),
                    cols / 32 * (storage / rows),
                    256,
                    &buffers,
                    &args,
                )?;
                continue;
            }
            let (stack, across) = layout.stack(tiles, l.apple11, l.cores, cols, self.k);
            let walk = if self.k <= 2048 {
                4
            } else if l.apple11 && layout == Layout::Plane && !(9..16).contains(&(tiles % 32)) {
                32
            } else {
                8
            };
            args.walk = stack.max(walk) as u32;
            args.stack = stack as u32;
            let groups = cols / (32 * across) * tiles.div_ceil(stack);
            let (prefix, width, constants) = if layout == Layout::Lookup {
                (
                    "shared_",
                    groups,
                    &[0, 0, 0, 0, 0, u32::from(!l.apple11)][..],
                )
            } else {
                ("", 16, &[0, 0, 0, 0, 0, 0, 1, 0, 0][..])
            };
            let name = format!("gguf_prefill_int8_{prefix}{fmt}_{ep}");
            p.call(
                Kernel::from(name.as_str()).constants(constants),
                (width, groups.div_ceil(width)),
                stack * across * 32,
                &buffers,
                &args,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn activation_policies_follow_hardware_and_family() {
        for o in 0..=3 {
            assert_eq!(
                Precision::select(Family::Qwen4, false, o),
                Precision::Bfloat
            );
        }
        assert_eq!(
            Precision::select(Family::Inkling, true, 0),
            Precision::Bfloat
        );
        assert_eq!(
            Precision::select(Family::Inkling, true, 2),
            Precision::Prefill
        );
        assert_eq!(
            Precision::select(Family::Muse, true, 0),
            Precision::EveryStep
        );
        assert_eq!(Precision::select(Family::Muse, true, 1), Precision::Bfloat);
        assert_eq!(
            Precision::select(Family::Qwen4, true, 3),
            Precision::EveryStep
        );
        assert!(Layout::for_format(37, false, 2048).is_none());
        assert!(Layout::for_format(37, true, 2048).is_some());
        for layout in [Layout::Plane, Layout::Byte, Layout::Byte64, Layout::Lookup] {
            for tiles in 1..=64 {
                let (stack, across) = layout.stack(tiles, true, 12, 6144, 4096);
                assert!(stack * across <= 8 && stack > 0);
            }
        }
    }
}
