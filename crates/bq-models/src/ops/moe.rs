// SPDX-License-Identifier: Apache-2.0
// Packed mixture of experts. See Splash 1.9.3 ops/MoE.
mod trellis;
use super::Linear;
use crate::{
    abi::*,
    descriptor::Layout,
    gpu::{Buf, Compute, Gpu, Kernel},
    weights::{Layer, Weight},
};
use anyhow::{ensure, Context, Result};
use bq_core::Family;
use std::mem::offset_of;

pub(crate) struct Moe {
    config: Layout,
    rows: usize,
    shared: usize,
    hidden: usize,
    slots: Buf,
    selected: Buf,
    weights: Buf,
    routes: Buf,
    reverse: Buf,
    tiles: Buf,
    count: Buf,
    seen: Buf,
    grouped: Buf,
    intermediate: Buf,
    output: Buf,
}

fn distinct<const N: usize>(mut ids: [u32; N]) -> [u32; N] {
    ids.sort_unstable();
    let mut end = 0;
    for i in 1..N {
        if ids[end] != ids[i] {
            end += 1;
            ids[end] = ids[i];
        }
    }
    let last = ids[end];
    ids[end + 1..].fill(last);
    ids
}

impl Moe {
    pub fn new(gpu: &Gpu, config: Layout, rows: usize, trellis: bool) -> Result<Self> {
        let shared = match config.family {
            Family::Inkling | Family::Nemo => 0,
            Family::Flint => 2,
            _ => 1,
        };
        let e = config.experts;
        let routes = rows * (config.top_k + shared);
        let tiles = routes.div_ceil(8) + e + shared;
        let hidden = if config.family == Family::Nemo {
            768
        } else {
            config.hidden
        };
        let slots = gpu.upload(&(0..e as u32).collect::<Vec<_>>())?;
        Ok(Self {
            config,
            rows,
            shared,
            slots,
            hidden,
            selected: gpu.alloc(routes * 4)?,
            weights: gpu.alloc(routes * 4)?,
            routes: gpu.alloc(routes * 4)?,
            reverse: gpu.alloc(routes * 4)?,
            tiles: gpu.alloc(tiles * size_of::<MoeTileDescriptor>())?,
            count: gpu.alloc(size_of::<MoeTileCount>() + tiles * (1 + hidden / 64) * 4)?,
            seen: gpu.alloc(e * 4)?,
            grouped: gpu.alloc(
                ((routes + 31) * (hidden * 2 + if trellis { hidden / 64 * 4 } else { 0 }))
                    .max(rows * e.max(256) * 4),
            )?,
            intermediate: gpu.alloc((routes + 31) * config.inner * if trellis { 4 } else { 2 })?,
            output: gpu.alloc(routes * hidden * 2)?,
        })
    }

    pub fn combine_params(&self, n: usize, residual: bool) -> MoeCombineParams {
        MoeCombineParams {
            rows: n as u32,
            hidden_size: self.hidden as u32,
            routes_per_row: (self.shared + self.config.top_k) as u32,
            residual: residual as u32,
        }
    }
    pub(super) fn scratch(&self) -> [&Buf; 3] {
        [&self.grouped, &self.intermediate, &self.output]
    }
    pub fn outputs(&self) -> [&Buf; 3] {
        [&self.output, &self.reverse, &self.weights]
    }

    pub fn combine(
        &self,
        p: &mut Compute<'_>,
        n: usize,
        residual: Option<&Buf>,
        y: &Buf,
    ) -> Result<()> {
        let (name, threads) = if n >= 64 {
            ("moe_combine_vec", 32)
        } else {
            ("moe_combine", 256)
        };
        p.call(
            name,
            (n, self.hidden / 256),
            threads,
            &[
                &self.output,
                &self.reverse,
                &self.weights,
                residual.unwrap_or(&self.output),
                y,
            ],
            &self.combine_params(n, residual.is_some()),
        )
    }

    /// The grid is written by the router. Down projections and their gates
    /// share a single indirect dispatch for small verification batches.
    pub fn experts(
        &self,
        p: &mut Compute<'_>,
        linear: &Linear,
        layer: &Layer,
        n: usize,
        x: &Buf,
        verified: Option<(&Buf, usize)>,
    ) -> Result<()> {
        self.routed(p, linear, layer, n, x, x, verified)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn routed(
        &self,
        p: &mut Compute<'_>,
        linear: &Linear,
        layer: &Layer,
        n: usize,
        router: &Buf,
        x: &Buf,
        verified: Option<(&Buf, usize)>,
    ) -> Result<()> {
        ensure!(n > 0 && n <= self.rows, "expert batch exceeds workspace");
        let Layout {
            inner: w,
            experts: e,
            top_k: k,
            ..
        } = self.config;
        let h = self.hidden;
        let ungated = self.config.family == Family::Nemo;
        let width = if e > 256 { 512 } else { 256 };
        let wide = if e > 256 { "_e512" } else { "" };
        let (suffix, activation) = match self.shared {
            0 => ("_s0", "_softcap4_25"),
            2 => ("_s2", ""),
            _ => ("", ""),
        };
        let route = MoeRouteParams {
            rows: n as u32,
            input_size: self.config.hidden as u32,
            experts: e as u32,
            top_k: k as u32,
        };
        linear.float(
            p,
            n,
            router,
            &layer["ffn_gate_inp.weight"],
            &self.grouped,
            width,
            0,
            true,
        )?;
        match self.shared {
            0 => p.call(
                format!("moe_route_select_f32{wide}_sigmoid_biased_s0").as_str(),
                n,
                width,
                &[
                    &self.grouped,
                    &layer["exp_probs_b.bias"],
                    &self.selected,
                    &self.weights,
                ],
                &MoeBiasedRouteParams {
                    route,
                    scale: if ungated { 3.16 } else { 8. },
                },
            )?,
            2 => p.call(
                "moe_route_select_f32_sigmoid_s2",
                n,
                width,
                &[&self.grouped, &self.selected, &self.weights],
                &route,
            )?,
            _ => p.call(
                format!("moe_route_select_f32{wide}").as_str(),
                n,
                width,
                &[
                    &self.grouped,
                    x,
                    &layer["ffn_gate_inp_shexp.weight"],
                    &self.selected,
                    &self.weights,
                ],
                &route,
            )?,
        }
        let trellis = layer["up"].mode == crate::weights::Mode::Trellis;
        let tile = if trellis && n * k <= e {
            16
        } else if !linear.quads && n * k <= e {
            8
        } else {
            32
        };
        let stream = layer.bank.as_ref().filter(|_| p.streaming());
        let chained = !trellis
            && layer.bank.is_none()
            && !ungated
            && verified.is_some()
            && n <= 64
            && (tile == 32 || n <= 32)
            && h <= 4096;
        let inplace = trellis || linear.quads || (!ungated && n <= 8);
        let (gate_cols, down_cols) = if trellis {
            (w / 64, h / 128)
        } else {
            (w / if ungated { 64 } else { 32 }, h / 64)
        };
        let max_tiles = (n * k / tile + e).min(n * k) + self.shared * n.div_ceil(tile);
        let group = MoeGroupParams {
            rows: n as u32,
            top_k: k as u32,
            tile_rows: tile as u32,
            experts: e as u32,
            gate_up_columns: gate_cols as u32,
            down_columns: down_cols as u32,
            streamed: 0,
            lanes: verified.map_or(0, |(_, n)| n as u32),
            chained: chained as u32,
            shared_apart: 0,
        };
        let mut bindings = vec![
            &self.selected,
            &self.tiles,
            &self.count,
            &self.routes,
            &self.reverse,
            &self.slots,
            &self.seen,
        ];
        let (step, threads) = if let Some((rows, _)) = verified {
            bindings.push(rows);
            ("_verified", width)
        } else {
            ("", 1024)
        };
        p.call(
            format!("moe_group_routes{step}{wide}{suffix}").as_str(),
            1,
            threads,
            &bindings,
            &group,
        )?;
        let routes = (self.shared + k) as u32;
        if !inplace {
            p.call(
                "moe_gather_rows",
                (max_tiles, h / 256),
                256,
                &[x, &self.routes, &self.tiles, &self.count, &self.grouped],
                &MoeGatherParams {
                    input_size: h as u32,
                    routes_per_row: routes,
                },
            )?;
        }
        let shared = |key: &str| -> Option<&Weight> { layer.get(key) };
        let gate = shared("ffn_gate_shexp.weight");
        let up = shared("ffn_up_shexp.weight").filter(|_| !ungated);
        let down = shared("ffn_down_shexp.weight").filter(|_| !ungated);
        let absent = [&self.slots; 3];
        let (g, u, d) = (
            layer.get("gate").unwrap_or(&layer["up"]),
            &layer["up"],
            &layer["down"],
        );
        // Each routed projection stores all three planes in one allocation.
        // Metal sees only GPU addresses in the table, so declare these reads.
        let capacity = layer.bank.as_ref().map_or(e, |bank| bank.capacity()) as u32;
        let params = MoeGgufGateUpParams {
            input_size: h as u32,
            output_size: w as u32,
            experts: e as u32,
            gate_routed_format: g.format,
            gate_shared_format: gate.unwrap_or(g).format,
            up_routed_format: u.format,
            up_shared_format: up.unwrap_or(u).format,
            floor_slots: capacity,
            chunk_slots: capacity,
            tiles: 0,
            input_rows: if inplace { n as u32 } else { 0 },
            routes_per_row: routes,
        };
        let lower = MoeGgufExpertParams {
            input_size: w as u32,
            output_size: h as u32,
            experts: e as u32,
            routed_format: d.format,
            shared_format: down.unwrap_or(d).format,
            floor_slots: capacity,
            chunk_slots: capacity,
            tiles: 0,
        };
        let mixed = if g.format != u.format || params.gate_shared_format != params.up_shared_format
        {
            "_mixed"
        } else {
            ""
        };
        let base = if linear.quads {
            "moe_expert_gguf_matrix"
        } else if tile == 8 {
            "moe_expert_gguf_m8"
        } else {
            "moe_expert_gguf_m32"
        };
        let [a, b, c, f] = distinct([
            g.format,
            params.gate_shared_format,
            u.format,
            params.up_shared_format,
        ]);
        let [j, l] = distinct([d.format, lower.shared_format]);
        let addresses = [layer.addresses.as_ref().context("missing expert table")?];
        let scales = layer.scales.as_ref().context("missing expert scales")?;
        let dispatch = |p: &mut Compute<'_>, tiles: &Buf, slots: &Buf| -> Result<()> {
            if trellis {
                return self.trellis(p, layer, x, tiles, slots, n, tile, max_tiles, linear.quads);
            }
            for proj in [g, u, d] {
                p.use_buffer(proj, false);
            }
            let mut bindings = vec![if inplace { x } else { &self.grouped }, tiles, &self.count];
            bindings.extend(gate.map_or(absent, Weight::planes));
            bindings.extend(up.map_or(absent, Weight::planes));
            bindings.extend([&self.intermediate, slots, scales, &self.routes]);
            let down_weights = down.map_or(absent, Weight::planes);
            if chained {
                bindings.extend(down_weights);
                bindings.push(&self.output);
                let name = format!("{base}_chained{mixed}{suffix}{activation}");
                p.call(
                    Kernel::from(name.as_str())
                        .constants(&[a, b, c, f, j, l])
                        .indirect(&self.count, offset_of!(MoeTileCount, chained_grid))
                        .extra(&addresses),
                    max_tiles * (gate_cols + down_cols),
                    64,
                    &bindings,
                    &MoeGgufChainedParams {
                        gate_up: params,
                        down: lower,
                        polls: 4096,
                    },
                )?;
            } else {
                if ungated {
                    let name = format!("{base}_up_s0_relu2c16");
                    let upper = MoeGgufUpParams {
                        up: MoeGgufExpertParams {
                            input_size: h as u32,
                            output_size: w as u32,
                            routed_format: u.format,
                            shared_format: u.format,
                            ..lower
                        },
                        routes_per_row: routes,
                    };
                    p.call(
                        Kernel::from(name.as_str())
                            .constants(&[a, b, c, f])
                            .indirect(&self.count, offset_of!(MoeTileCount, gate_up_grid))
                            .extra(&addresses),
                        (gate_cols, max_tiles),
                        64,
                        &[
                            bindings[0],
                            tiles,
                            &self.count,
                            &self.intermediate,
                            slots,
                            scales,
                            &self.routes,
                        ],
                        &upper,
                    )?;
                } else {
                    let name = format!("{base}_gate_up{mixed}{suffix}{activation}");
                    p.call(
                        Kernel::from(name.as_str())
                            .constants(&[a, b, c, f])
                            .indirect(&self.count, offset_of!(MoeTileCount, gate_up_grid))
                            .extra(&addresses),
                        (gate_cols, max_tiles),
                        64,
                        &bindings,
                        &params,
                    )?;
                }
                let name = format!("{base}_down{suffix}");
                let constants = [j, l, 0, 0, 0, 0, 1];
                let [a, b, c] = down_weights;
                p.call(
                    Kernel::from(name.as_str())
                        .constants(&constants[..if linear.quads { 7 } else { 2 }])
                        .indirect(&self.count, offset_of!(MoeTileCount, down_grid))
                        .extra(&addresses),
                    (down_cols, max_tiles),
                    64,
                    &[
                        &self.intermediate,
                        tiles,
                        &self.count,
                        a,
                        b,
                        c,
                        &self.output,
                        slots,
                        scales,
                    ],
                    &lower,
                )?;
            }
            Ok(())
        };
        if let Some(bank) = stream {
            p.boundary()?;
            let mut count = self.count.get::<MoeTileCount>(0);
            let size = count.tiles as usize;
            ensure!(size > 0 && size <= max_tiles, "invalid routed tile count");
            let mut desc = vec![MoeTileDescriptor::default(); size];
            self.tiles.read(&mut desc);
            let mut start = 0;
            while start < size {
                if start != 0 {
                    p.boundary()?;
                }
                // Routing sorts by expert. A run ends before its first
                // expert without a slot, never in the middle of a tile.
                let mut end = start;
                let mut ids = Vec::new();
                while end < size {
                    let id = desc[end].expert;
                    if id < e as u32 && ids.last() != Some(&id) {
                        if ids.len() == bank.capacity() {
                            break;
                        }
                        ids.push(id);
                    }
                    end += 1;
                }
                bank.load(p, &ids, addresses[0])?;
                count.tiles = (end - start) as u32;
                count.resident = count.tiles;
                count.gate_up_grid[1] = count.tiles;
                count.down_grid[1] = count.tiles;
                self.count.write(&[count]);
                dispatch(
                    p,
                    &self.tiles.at(start * size_of::<MoeTileDescriptor>()),
                    bank.slots(),
                )?;
                start = end;
            }
        } else {
            dispatch(p, &self.tiles, &self.slots)?;
        }
        if let (Some(gate), Some(up), Some(down)) = (gate, up, down) {
            if gate.update.is_some() || up.update.is_some() || down.update.is_some() {
                linear.replace_shared(
                    p,
                    n,
                    x,
                    [gate, up, down],
                    &self.reverse,
                    &self.output,
                    &self.combine_params(n, false),
                )?;
            }
        }
        Ok(())
    }
}
