// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 model/Runtime::encodeCapture.
//! Save one complete page inside a retained verification path. Each
//! kernel checks the accepted mask before it writes the snapshot.
use crate::{
    abi::GDNFoldParams,
    gpu::{Buf, Compute, Kernel},
    state::{Batch, Snapshot, State},
};
use anyhow::Result;
use bq_core::Family;

pub(crate) struct Fold<'a> {
    pub state: &'a State,
    pub snapshot: &'a Snapshot,
    pub position: usize,
    pub step: usize,
    pub rows: usize,
    pub path: Buf,
    pub layout: Buf,
}

impl<'a> Fold<'a> {
    pub fn new(b: &'a Batch<'_>, i: usize, rows: usize, snapshot: &'a Snapshot) -> Self {
        let lane = &b.seq[i];
        Self {
            state: lane.state,
            snapshot,
            position: lane.pos,
            step: b.n,
            rows,
            path: b.paths.at(i * 4),
            layout: b.layout.at(i * 8),
        }
    }

    /// Auxiliary history follows the recurrent matrices. The cached
    /// matrices can be compressed while the live cell stays full size.
    pub fn aux(&self) -> [u64; 2] {
        let g = self.state.geom;
        let offset = g.cached() - (g.cell - g.aux());
        [
            self.state.current().address() + g.aux() as u64,
            self.snapshot.cell.address() + offset as u64,
        ]
    }

    pub fn recurrent(&self, p: &mut Compute<'_>) -> Result<()> {
        let g = self.state.geom;
        if g.gdn == 0 {
            return Ok(());
        }
        let exact = if g.compact { "" } else { "_exact" };
        let state = if g.bf16_state { "_bf16_state" } else { "" };
        let (name, heads, constants) = if g.model.family == Family::Nemo {
            (
                format!("delta_product_fold{exact}{state}"),
                super::nemo::SPECIALIZE[0] as usize,
                &super::nemo::SPECIALIZE[..],
            )
        } else {
            let heads = g.model.gdn_heads();
            let suffix = match heads {
                32 => "_vh32",
                64 => "_vh64",
                _ => "",
            };
            (
                format!("verify_gdn_fold{exact}{suffix}{state}"),
                heads,
                &[][..],
            )
        };
        let cell = self.state.next();
        let params = GDNFoldParams {
            conv_layer_bytes: g.conv as u64,
            recurrent_layer_bytes: g.recurrent as u64,
            convolution_state_bytes: (g.conv * g.gdn) as u64,
            codes_layer_bytes: if g.compact {
                g.code_bytes()
            } else {
                g.recurrent
            } as u64,
            rows: self.rows as u32,
            padding: 0,
        };
        p.call(
            Kernel::from(name.as_str()).constants(constants),
            (heads, g.gdn),
            256,
            &[cell, &self.snapshot.cell, &cell.at(g.cell), &self.path],
            &params,
        )
    }
}
