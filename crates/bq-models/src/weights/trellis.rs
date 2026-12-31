// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 OqhImage. Code and word order follow FITQ 1.0.
use super::source::trellis::{reorder, Planes};
use super::{Encoding, Mode, Rows, Section, Weight};
use crate::gpu::Gpu;
use anyhow::{ensure, Result};

/// Each expert's three regions contain stripe-ordered code words, packed
/// input and output signs, and a full precision scale for each output.
pub(super) fn sizes(rows: usize, k: usize, code: u32) -> [u64; 3] {
    [
        (rows * k / 64 * code as usize) as u64,
        ((k + rows) / 8) as u64,
        (rows * 4) as u64,
    ]
}
fn put(view: Planes<'_>, w: &Weight, at: usize, scratch: &mut Vec<u8>) -> Result<()> {
    let rows = view.scales.len() / 4;
    let [bytes, signs, scales] = sizes(rows, w.cols, w.format).map(|n| n as usize);
    ensure!(
        view.words.len() == bytes && view.input.len() + view.output.len() == signs,
        "oQh plane length mismatch"
    );
    ensure!(
        view.scales.as_chunks::<4>().0.iter().all(|&bytes| {
            let scale = f32::from_le_bytes(bytes);
            scale.is_finite() && scale != 0.
        }),
        "invalid oQh row scale"
    );
    w.meta.write_at(at * scales, view.scales);
    w.second.write_at(at * signs, view.input);
    w.second
        .write_at(at * signs + view.input.len(), view.output);
    let tile_bytes = w.cols / 16 * w.format as usize * 4;
    let span = ((4 << 20) / tile_bytes).max(1) * tile_bytes;
    for (j, raw) in view.words.chunks(span).enumerate() {
        scratch.resize(raw.len(), 0);
        reorder(raw, scratch, w.cols, w.format as usize);
        w.data.write_at(at * bytes + j * span, scratch);
    }
    Ok(())
}

pub(super) fn load_slot(t: Rows<'_>, w: &Weight, slot: usize, scratch: &mut Vec<u8>) -> Result<()> {
    let mut parts = t.trellis_planes()?;
    ensure!(parts.len() == 1, "expected one oQh expert");
    put(parts.remove(0), w, slot, scratch)
}
pub(super) fn upload(gpu: &Gpu, section: &Section<'_>, code: u32) -> Result<Weight> {
    let mut parts = Vec::new();
    for part in &section.parts {
        ensure!(
            part.encoding == Encoding::Trellis(code),
            "mixed oQh code widths"
        );
        parts.extend(part.trellis_planes()?);
    }
    let count = parts.len();
    let cols = section.cols;
    let rows = section.rows;
    ensure!(
        count > 0
            && rows.is_multiple_of(count)
            && parts.iter().all(|p| p.scales.len() == rows / count * 4),
        "uneven oQh expert geometry"
    );
    let [a, b, c] = sizes(rows / count, cols, code).map(|n| n as usize * count);
    let raw = gpu.alloc(a + b + c)?;
    let weight = Weight {
        mode: Mode::Trellis,
        cols,
        rows,
        format: code,
        signs: None,
        update: None,
        data: raw.view(0, a),
        second: raw.view(a, b),
        meta: raw.view(a + b, c),
    };
    let mut scratch = vec![];
    for (i, view) in parts.into_iter().enumerate() {
        put(view, &weight, i, &mut scratch)?;
    }
    Ok(weight)
}
