// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 ops/GDN and ExecutionPlans.
//! Gated DeltaNet. Prefill scans a sequence in blocks, cutting it at
//! the prefix-cache boundary. Verification consumes the last accepted
//! path from a tape before evaluating the next tree.
use super::{Epilogue, Linear};
use crate::{
    abi::*,
    descriptor::Layout,
    gpu::{Buf, Compute, Kernel},
    state::{Batch, Geometry, Sequence, CHUNK},
    weights::Layer,
};
use anyhow::Result;
use bq_core::Family;

pub(super) struct Gdn {
    heads: usize,
    packed_width: usize,
    flags: u32,
    suffix: &'static str,
    scan: &'static str,
    state: &'static str,
    packed: Buf,
    hidden: Buf,
    keys: Buf,
    values: Buf,
    decay: Buf,
    beta: Buf,
    recurrent: Buf,
}

impl Gdn {
    pub fn new(mut scratch: super::Scratch<'_>, g: Geometry) -> Result<Self> {
        let Layout { family, .. } = g.model;
        let heads = g.model.gdn_heads();
        let (packed_width, suffix, scan) = match heads {
            32 => (12544, "_vh32", "_vh32"),
            48 if family == Family::FlashNext => (16512, "_p16512", ""),
            48 => (16640, "", ""),
            64 => (20736, "_vh64", "_vh64"),
            _ => anyhow::bail!("unsupported GDN geometry"),
        };
        let bytes = CHUNK * heads * 128 * 2;
        Ok(Self {
            heads,
            packed_width,
            suffix,
            scan,
            flags: u32::from(g.tiled_heads) | (u32::from(g.model.hyper()) << 1),
            state: if g.bf16_state { "_bf16_state" } else { "" },
            packed: scratch.alloc(CHUNK * packed_width * 2)?,
            hidden: scratch.alloc(bytes)?,
            keys: scratch.alloc(CHUNK * 4096 * 2)?,
            values: scratch.alloc(bytes)?,
            decay: scratch.alloc(CHUNK * (heads + 32) * 4)?,
            beta: scratch.alloc(CHUNK * heads * 2)?,
            recurrent: scratch.alloc(bytes)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        p: &mut Compute<'_>,
        linear: &Linear,
        l: &Layer,
        b: &Batch<'_>,
        index: usize,
        x: &Buf,
        y: &Buf,
        prepared: bool,
        residual: Option<&Buf>,
    ) -> Result<()> {
        let v = self.heads * 128;
        linear.project(
            p,
            b.n,
            x,
            &[
                (&l["qkv"], 0),
                (&l["z"], 4096 + v),
                (&l["beta_alpha"], 4096 + v * 2),
            ],
            &self.packed,
            self.packed_width,
            Epilogue::Plain,
            prepared,
        )?;
        let out = &l["ssm_out.weight"];
        let table = b.decode && linear.table_input(out, b.n);
        if b.decode {
            self.verify(p, linear, l, b, index, table)?;
        } else {
            for seq in &b.seq {
                self.prefill(p, linear, l, seq, index)?;
            }
            let args = GDNGatePrefillParams {
                flags: self.flags,
                rows: b.n as u32,
            };
            p.call(
                format!("prefill_gdn_gate{}_f32", self.suffix).as_str(),
                (b.n * self.heads).div_ceil(32),
                256,
                &[
                    &self.recurrent,
                    &self.packed,
                    &l["ssm_norm.weight"],
                    &self.hidden,
                ],
                &args,
            )?;
        }
        let ep = residual.map_or(Epilogue::Plain, Epilogue::Residual);
        linear.one(p, b.n, &self.hidden, out, y, ep, table)
    }

    fn verify(
        &self,
        p: &mut Compute<'_>,
        linear: &Linear,
        l: &Layer,
        b: &Batch<'_>,
        index: usize,
        table: bool,
    ) -> Result<()> {
        let g = b.geom();
        let mut args = GDNDecodeBatchParams {
            flags: self.flags,
            layer: index as u32,
            conv_layer_bytes: g.conv as u64,
            recurrent_layer_bytes: g.recurrent as u64,
            convolution_state_bytes: (g.conv * g.gdn) as u64,
            ..Default::default()
        };
        let mut most = b.bound;
        for (i, s) in b.seq.iter().enumerate() {
            args.pending_path[i] = s.state.pending;
            most = most.max(s.state.pending.count_ones() as usize);
        }
        let long = if most > 8 { "_r16" } else { "" };
        let large = linear.quads && self.heads * b.lanes() <= linear.cores;
        let groups = if large { "_sg16" } else { "" };
        let form = if table { "_table16" } else { "" };
        let name = format!(
            "verify_gdn_fused{form}{}_f32{groups}{}{long}",
            self.suffix, self.state
        );
        let bindings = [
            &self.packed,
            &l["conv"],
            &l["ssm_a"],
            &l["ssm_dt.bias"],
            &l["ssm_norm.weight"],
            &self.hidden,
            &b.tree,
            &b.layout,
            &linear.table,
            &linear.sums,
        ];
        p.call(
            Kernel::from(name.as_str()).extra(&[&b.gdn]),
            (self.heads, b.lanes()),
            if large { 512 } else { 256 },
            &bindings[..if table { 10 } else { 8 }],
            &args,
        )
    }

    fn prefill(
        &self,
        p: &mut Compute<'_>,
        linear: &Linear,
        l: &Layer,
        s: &Sequence<'_>,
        index: usize,
    ) -> Result<()> {
        let g = s.state.geom;
        let conv_off = index * g.conv;
        let state_off = g.gdn * g.conv + index * g.recurrent;
        let mut input = s.state.current();
        let mut begin = 0;
        let v = self.heads * 128;
        let accel = linear.quads;
        let halves = accel
            && self.heads.div_ceil(linear.cores) * 16 < self.heads.div_ceil(2 * linear.cores) * 28;
        let alu = if accel { "" } else { "_alu" };
        let half = if halves { "_halves" } else { "" };
        let scan = self.scan;
        let state = self.state;
        while begin < s.rows {
            let (end, output) = match s.capture {
                Some((at, snap)) if at > begin && at < s.rows => (at, &snap.cell),
                _ => (s.rows, s.state.next()),
            };
            let n = end - begin;
            let packed = self.packed.at((s.first + begin) * self.packed_width * 2);
            let rows = self.recurrent.at((s.first + begin) * v * 2);
            let args = GDNPrefillParams {
                tokens: n as u32,
                packed_width: self.packed_width as u32,
            };
            let conv = input.at(conv_off);
            let conv_out = output.at(conv_off);
            let recurrent = input.at(state_off);
            let rec_out = output.at(state_off);
            if n >= 32.max(linear.cores) {
                p.call(
                    format!("prefill_gdn_prepare_blocks{alu}{scan}").as_str(),
                    (16, n.div_ceil(16)),
                    128,
                    &[
                        &packed,
                        &l["conv"],
                        &conv,
                        &conv_out,
                        &self.keys,
                        &l["ssm_a"],
                        &l["ssm_dt.bias"],
                        &self.values,
                    ],
                    &args,
                )?;
                p.call(
                    format!("prefill_gdn_scan_blocks{half}{alu}{scan}{state}").as_str(),
                    v / if halves { 16 } else { 32 },
                    if accel { 64 } else { 128 },
                    &[
                        &packed,
                        &l["conv"],
                        &conv,
                        &self.keys,
                        &self.values,
                        &recurrent,
                        &rec_out,
                        &rows,
                    ],
                    &args,
                )?;
            } else {
                let queries = self.keys.at(n * 2048 * 2);
                p.call(
                    format!("prefill_gdn_prepare{}", self.suffix).as_str(),
                    n * 16,
                    128,
                    &[
                        &packed,
                        &l["conv"],
                        &conv,
                        &conv_out,
                        &queries,
                        &self.keys,
                        &self.values,
                        &l["ssm_a"],
                        &l["ssm_dt.bias"],
                        &self.decay,
                        &self.beta,
                    ],
                    &args,
                )?;
                p.call(
                    format!("prefill_gdn_scan{scan}{state}").as_str(),
                    v / 16,
                    64,
                    &[
                        &queries,
                        &self.keys,
                        &self.values,
                        &self.decay,
                        &self.beta,
                        &recurrent,
                        &rec_out,
                        &rows,
                    ],
                    &args,
                )?;
            }
            if let Some((at, snap)) = s.capture.filter(|(at, _)| *at == s.rows && end == s.rows) {
                debug_assert_eq!(at, end);
                for (from, offset, size) in [
                    (&conv_out, conv_off, g.conv),
                    (&rec_out, state_off, g.recurrent),
                ] {
                    p.call(
                        "state_copy",
                        size.div_ceil(4096),
                        256,
                        &[from, &snap.cell.at(offset)],
                        &StateCodecParams {
                            state_layer_bytes: size as u64,
                            codes_layer_bytes: size as u64,
                            threads_per_layer: (size / 16) as u32,
                            ..Default::default()
                        },
                    )?;
                }
            }
            begin = end;
            input = output;
        }
        Ok(())
    }
}
