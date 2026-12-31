// SPDX-License-Identifier: Apache-2.0
// Rust implementation of Splash 1.9.3 addTrellisExperts.
use super::{distinct, Moe};
use crate::{
    abi::*,
    gpu::{Buf, Compute, Kernel},
    ops::linear::rotation,
    weights::{Layer, Mode},
};
use anyhow::{ensure, Context, Result};
use std::mem::offset_of;

impl Moe {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn trellis(
        &self,
        p: &mut Compute<'_>,
        l: &Layer,
        x: &Buf,
        tiles: &Buf,
        slots: &Buf,
        n: usize,
        tile: usize,
        max_tiles: usize,
        quads: bool,
    ) -> Result<()> {
        let shape = self.config;
        let capacity = l.bank.as_ref().map_or(shape.experts, |b| b.capacity()) as u32;
        let addresses = [l.addresses.as_ref().context("missing trellis addresses")?];
        let routes = shape.top_k + 1;
        let rows = n * routes + tile - 1;
        ensure!(
            self.shared == 1
                && l["gate"].format == l["up"].format
                && l["ffn_gate_shexp.weight"].format == l["ffn_up_shexp.weight"].format,
            "inconsistent trellis gate and up"
        );
        for key in ["gate", "up", "down"] {
            ensure!(l[key].mode == Mode::Trellis, "mixed trellis experts");
            p.use_buffer(&l[key], false);
        }
        let name = format!("moe_trellis_pass_{}{tile}", if quads { "m" } else { "sm" });
        let threads = if tile == 16 && quads { 512 } else { 256 };
        let scales = l.scales.as_ref().context("missing trellis scales")?;
        for lower in [false, true] {
            let (key, shared, other, src, out, grid, projection) = if lower {
                (
                    "down",
                    "ffn_down_shexp.weight",
                    "ffn_down_shexp.weight",
                    &self.intermediate,
                    &self.output,
                    offset_of!(MoeTileCount, down_grid),
                    2,
                )
            } else {
                (
                    "gate",
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    x,
                    &self.intermediate,
                    offset_of!(MoeTileCount, gate_up_grid),
                    0,
                )
            };
            let (routed, shared, second) = (&l[key], &l[shared], &l[other]);
            let k = shared.cols;
            let width = shared.rows;
            let block = rotation(k);
            let sums = (rows * k * 2).next_multiple_of(16);
            ensure!(
                shared.mode == Mode::Trellis
                    && second.mode == Mode::Trellis
                    && block >= 64
                    && sums + rows * (k / block) * 4 <= self.grouped.len,
                "invalid trellis rotation geometry"
            );
            let rotate = MoeTrellisRotateParams {
                width: k as u32,
                output_size: width as u32,
                experts: shape.experts as u32,
                floor_slots: capacity,
                chunk_slots: capacity,
                projection,
                tiles: 0,
                routes_per_row: routes as u32,
                source: u32::from(!lower),
                sums_offset: sums as u32,
            };
            p.call(
                Kernel::from(format!("moe_trellis_rotate_b{block}").as_str()).extra(&addresses),
                (k / block, max_tiles, tile),
                (block / 2).min(256),
                &[
                    src,
                    tiles,
                    &self.count,
                    &self.routes,
                    slots,
                    &shared.second,
                    &self.grouped,
                ],
                &rotate,
            )?;
            let params = MoeTrellisPassParams {
                input_size: k as u32,
                output_size: width as u32,
                experts: shape.experts as u32,
                routed_code: routed.format,
                shared_code: shared.format,
                floor_slots: capacity,
                chunk_slots: capacity,
                tiles: 0,
                block: block as u32,
                sums_offset: sums as u32,
                projection,
            };
            let [a, b, c] = shared.planes();
            let [d, e, f] = second.planes();
            let codes = distinct([routed.format, shared.format, second.format]);
            p.call(
                Kernel::from(name.as_str())
                    .constants(&codes)
                    .indirect(&self.count, grid)
                    .extra(&addresses),
                (width / if lower { 128 } else { 64 }, max_tiles),
                threads,
                &[
                    &self.grouped,
                    tiles,
                    &self.count,
                    slots,
                    scales,
                    a,
                    b,
                    c,
                    d,
                    e,
                    f,
                    out,
                ],
                &params,
            )?;
        }
        Ok(())
    }
}
