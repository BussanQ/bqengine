// SPDX-License-Identifier: Apache-2.0
// Based on Splash 1.9.3 MuseGlimmerVision and PixtralVision.
//! Both towers operate directly on interleaved Q/K rows. Muse attends
//! within 32x32 windows except at every fourth block and the last block.
use super::{
    dense::{Dense, DevicePlan, Norm},
    weights::{Destination, Loader},
    Shape,
};
use crate::{
    abi::*,
    gpu::{Buf, Compute, Gpu},
    weights::Source,
    Image,
};
use anyhow::{ensure, Result};

struct Block<T = Buf> {
    norm: Norm<T>,
    qk: Dense<T>,
    value: Option<Dense<T>>,
    proj: Dense<T>,
    mlp: Norm<T>,
    gate: Option<Dense<T>>,
    up: Dense<T>,
    down: Dense<T>,
}
pub(super) struct Tower<T = Buf> {
    patch: Dense<T>,
    positions: Option<T>,
    pre: Norm<T>,
    post: Norm<T>,
    blocks: Vec<Block<T>>,
    merge: Dense<T>,
    middle: Dense<T>,
    output: Dense<T>,
}

impl<T: Clone> Tower<T> {
    pub fn load<D: Destination<Buffer = T>>(
        gpu: &D,
        src: &Source,
        s: Shape,
        muse: bool,
    ) -> Result<Self> {
        let root = if src.has("model.vision_tower.patch_embedder.patch_embedding.weight")
            || src.has("model.vision_tower.patch_conv.weight")
        {
            "model."
        } else {
            ""
        };
        let r = Loader {
            gpu,
            src,
            shape: s,
            root,
        };
        let h = s.h;
        let patch = patch(&r, muse)?;
        let norm = |gg: &str, st: &str| -> Result<Norm<T>> {
            let name = r.tensor(gg, st);
            if muse {
                return r.norm(&name);
            }
            let weights = r.vector(&format!("{name}.weight"), h, h)?;
            Ok(Norm {
                bias: weights.clone(),
                weights,
            })
        };
        let positions = if muse {
            let name = r.tensor(
                "v.position_embd.weight",
                "vision_tower.patch_embedder.position_embedding_table.weight",
            );
            Some(r.vector(&name, 1024 * h, 1024 * h)?)
        } else {
            None
        };
        let pre = norm("v.pre_ln", "vision_tower.ln_pre")?;
        let mut blocks = Vec::with_capacity(s.depth);
        for i in 0..s.depth {
            let stem = if muse {
                format!("vision_tower.layers.{i}.")
            } else {
                format!("vision_tower.transformer.layers.{i}.")
            };
            let module = |gg: &str, a: &str, b: &str| {
                r.tensor(
                    &format!("v.blk.{i}.{gg}"),
                    &format!("{stem}{}", if muse { a } else { b }),
                )
            };
            let layer = |gg: &str, a: &str, b: &str| {
                norm(
                    &format!("v.blk.{i}.{gg}"),
                    &format!("{stem}{}", if muse { a } else { b }),
                )
            };
            let parts = if muse { 2 } else { 3 };
            let weights = gpu.alloc(parts * h * h * 2)?;
            let bias = gpu.alloc(parts * h * 2)?;
            for (j, key) in ["q", "k", "v"].into_iter().take(parts).enumerate() {
                let name = module(
                    &format!("attn_{key}"),
                    &format!("attn.{key}_proj"),
                    &format!("attention.{key}_proj"),
                );
                let mut values = r.matrix(&format!("{name}.weight"), h, h)?;
                let mut biases = if muse {
                    r.values(&format!("{name}.bias"), h)?
                } else {
                    vec![0; h]
                };
                if D::READ && !src.gguf() && j < 2 {
                    pair(&mut values, h, h / 16);
                    pair(&mut biases, 1, h / 16);
                }
                gpu.copy(&weights, j * h * h * 2, &values);
                gpu.copy(&bias, j * h * 2, &biases);
            }
            blocks.push(Block {
                qk: Dense {
                    cols: h,
                    rows: parts * h,
                    weights,
                    bias,
                    scale: None,
                },
                norm: layer("ln1", "norm1", "attention_norm")?,
                value: muse
                    .then(|| r.dense(&module("attn_v", "attn.v_proj", ""), h, h, true, None))
                    .transpose()?,
                proj: r.dense(
                    &module("attn_out", "attn.proj", "attention.o_proj"),
                    h,
                    h,
                    muse,
                    None,
                )?,
                mlp: layer("ln2", "norm2", "ffn_norm")?,
                gate: (!muse)
                    .then(|| {
                        r.dense(
                            &module("ffn_gate", "", "feed_forward.gate_proj"),
                            h,
                            s.inner,
                            false,
                            None,
                        )
                    })
                    .transpose()?,
                up: r.dense(
                    &module("ffn_up", "mlp.fc1", "feed_forward.up_proj"),
                    h,
                    s.inner,
                    muse,
                    None,
                )?,
                down: r.dense(
                    &module("ffn_down", "mlp.fc2", "feed_forward.down_proj"),
                    s.inner,
                    h,
                    muse,
                    None,
                )?,
            });
        }
        let (post, first, second, third) = if muse {
            (
                norm("v.post_ln", "vision_tower.ln_post")?,
                r.tensor("mm.0", "vision_adapter.fc1"),
                r.tensor("mm.1", "vision_adapter.fc2"),
                r.tensor("mm.2", "vision_projection"),
            )
        } else {
            (
                norm("mm.input_norm", "multi_modal_projector.norm")?,
                r.tensor(
                    "mm.patch_merger",
                    "multi_modal_projector.patch_merger.merging_layer",
                ),
                r.tensor("mm.1", "multi_modal_projector.linear_1"),
                r.tensor("mm.2", "multi_modal_projector.linear_2"),
            )
        };
        let width = if muse { 4096 } else { 2048 };
        let mid = if muse { width } else { s.out };
        Ok(Self {
            patch,
            positions,
            pre,
            blocks,
            post,
            merge: r.dense(&first, h * 4, width, false, None)?,
            middle: r.dense(&second, width, mid, false, None)?,
            output: r.dense(&third, mid, s.out, false, None)?,
        })
    }
}
impl Tower {
    pub fn image(
        &self,
        gpu: &Gpu,
        plan: DevicePlan,
        s: Shape,
        im: &Image,
        pixels: &Buf,
    ) -> Result<Buf> {
        let muse = self.positions.is_some();
        let h = s.h;
        let dim = h / 16;
        let n = im.h as usize * im.w as usize;
        let merged = n / (4 * im.pool.pow(2) as usize);
        let padded = merged.next_multiple_of(64);
        let rows = n.next_multiple_of(64);
        let parts = if muse { 2 } else { 3 };
        let hidden = gpu.alloc(rows * h * 4)?;
        let norm = gpu.alloc(rows * h * 2)?;
        let qk = gpu.alloc((rows + 128) * parts * h * 2)?;
        let values = gpu.alloc(((rows + 128) * h).max(padded * self.merge.rows) * 2)?;
        let ctx = gpu.alloc((rows * h).max(padded * 4 * h) * 2)?;
        let mlp = gpu.alloc((rows.min(4096) * s.inner).max(padded * 4 * h) * 2)?;
        let cos = gpu.alloc(n * dim * 4)?;
        let sin = gpu.alloc(if muse { n * dim * 4 } else { 4 })?;
        let out = gpu.alloc(merged * s.out * 2)?;
        let grid = VisionGridParams {
            grid_height: im.h,
            grid_width: im.w,
        };
        let frames = MuseGlimmerGridParams {
            grid_height: im.h,
            grid_width: im.w,
            frames: im.frames,
            pool: im.pool,
        };
        let normalize = |p: &mut Compute<'_>, weight: &Norm, first: bool| -> Result<()> {
            let y = if first { &hidden } else { &norm };
            if muse {
                return weight.layer(p, n, &hidden, y, 1e-5, first);
            }
            let name = if first {
                "norm_rms_f32_rows_e5"
            } else {
                "norm_rms_f32_input_e5"
            };
            p.call(name, n, 256, &[&hidden, &weight.weights, y], &(h as u32))
        };
        gpu.run(|p| {
            if let Some(position) = &self.positions {
                p.call(
                    "muse_glimmer_vision_patchify",
                    n,
                    256,
                    &[pixels, &ctx],
                    &frames,
                )?;
                p.call(
                    "muse_glimmer_vision_prepare_positions",
                    n,
                    256,
                    &[position, &hidden, &cos, &sin],
                    &grid,
                )?;
            } else {
                p.call(
                    "pixtral_vision_patchify",
                    n,
                    256,
                    &[pixels, &ctx, &hidden],
                    &grid,
                )?;
                p.call(
                    "pixtral_vision_rope_table",
                    im.h.max(im.w) as usize,
                    256,
                    &[&cos],
                    &(),
                )?;
            }
            plan.linear(p, n, &ctx, &self.patch, &hidden, "_residual")?;
            normalize(p, &self.pre, true)?;
            for (i, b) in self.blocks.iter().enumerate() {
                normalize(p, &b.norm, false)?;
                plan.linear(p, n, &norm, &b.qk, &qk, "")?;
                if let Some(v) = &b.value {
                    plan.linear(p, n, &norm, v, &values, "")?;
                    p.call("muse_glimmer_vision_rope", n, 256, &[&qk, &cos, &sin], &())?;
                } else {
                    p.call("pixtral_vision_rope", n, 256, &[&qk, &cos], &grid)?;
                }
                let run = |p: &mut Compute<'_>, start: usize, count: usize| {
                    let offset = start * h * 2;
                    let base = parts * offset;
                    let v = if muse {
                        values.at(offset)
                    } else {
                        qk.at(base + 4 * h)
                    };
                    plan.interleaved(
                        p,
                        count,
                        dim,
                        parts,
                        [&qk.at(base), &qk.at(base + h * 2), &v, &ctx.at(offset)],
                    )
                };
                if muse && i % 4 != 3 && i + 1 != s.depth {
                    let mut start = 0;
                    for y in (0..im.h).step_by(32) {
                        for x in (0..im.w).step_by(32) {
                            let count = ((im.h - y).min(32) * (im.w - x).min(32)) as usize;
                            run(p, start, count)?;
                            start += count;
                        }
                    }
                } else {
                    run(p, 0, n)?;
                }
                plan.linear(p, n, &ctx, &b.proj, &hidden, "_residual")?;
                normalize(p, &b.mlp, false)?;
                for first in (0..n).step_by(4096) {
                    let count = 4096.min(n - first);
                    let input = norm.at(first * h * 2);
                    let ep = if let Some(gate) = &b.gate {
                        plan.linear(p, count, &input, gate, &mlp, "")?;
                        "_silu_gated"
                    } else {
                        "_gelu_erf"
                    };
                    plan.linear(p, count, &input, &b.up, &mlp, ep)?;
                    plan.linear(
                        p,
                        count,
                        &mlp,
                        &b.down,
                        &hidden.at(first * h * 4),
                        "_residual",
                    )?;
                }
            }
            normalize(p, &self.post, false)?;
            if muse {
                p.call(
                    "muse_glimmer_vision_merge",
                    merged,
                    256,
                    &[&norm, &mlp],
                    &frames,
                )?;
            } else {
                p.call("pixtral_vision_merge", merged, 256, &[&norm, &mlp], &())?;
            }
            plan.linear(
                p,
                merged,
                &mlp,
                &self.merge,
                &values,
                if muse { "_gelu_erf" } else { "" },
            )?;
            plan.linear(
                p,
                merged,
                &values,
                &self.middle,
                &mlp,
                if muse { "_gelu_erf" } else { "_gelu_tanh" },
            )?;
            plan.linear(p, merged, &mlp, &self.output, &out, "")
        })?;
        Ok(out)
    }
}

fn pair(data: &mut [u16], width: usize, head: usize) {
    let mut scratch = vec![0u16; head * width];
    for x in data.chunks_exact_mut(head * width) {
        scratch.copy_from_slice(x);
        for (i, row) in x.chunks_exact_mut(width).enumerate() {
            let j = i / 2 + i % 2 * (head / 2);
            row.copy_from_slice(&scratch[j * width..(j + 1) * width]);
        }
    }
}

fn patch<D: Destination>(r: &Loader<'_, D>, muse: bool) -> Result<Dense<D::Buffer>> {
    let h = r.shape.h;
    let frames = if muse { 2 } else { 1 };
    let cols = if muse { 1280 } else { 640 };
    let mut out = vec![0u16; if D::READ { h * cols } else { 0 }];
    let name = r.tensor(
        "v.patch_embd.weight",
        if muse {
            "vision_tower.patch_embedder.patch_embedding.weight"
        } else {
            "vision_tower.patch_conv.weight"
        },
    );
    let dims = r.src.dims(&name)?;
    let last = !muse && dims.first() == Some(&3);
    let shards = if r.src.gguf() { frames } else { 1 };
    for shard in 0..shards {
        let key = if shard == 0 {
            name.clone()
        } else {
            format!("{name}.{shard}")
        };
        let per = frames / shards;
        let width = 3 * 196 * per;
        ensure!(r.src.dims(&key)?.last() == Some(&h), "invalid patch shape");
        let values = r.values(&key, h * width)?;
        for (dst, row) in out.chunks_exact_mut(cols).zip(values.chunks_exact(width)) {
            for i in 0..width {
                let ch = i / 196 % 3;
                let frame = i / 588;
                let index = if last { i % 196 * 3 + ch } else { i };
                dst[(ch * frames + frame + shard) * 196 + i % 196] = row[index];
            }
        }
    }
    Ok(Dense {
        cols,
        rows: h,
        weights: r.gpu.upload(&out)?,
        bias: r.gpu.alloc(2 * h)?,
        scale: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bq_core::Family;
    use half::bf16;
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn windowed_images_and_pooled_frames() -> Result<()> {
        let gpu = Gpu::new(1 << 30)?;
        for family in [Family::Nemo, Family::Muse] {
            let muse = family == Family::Muse;
            let mut s = Shape::new(crate::descriptor::Layout::for_family(family));
            s.depth = if muse { 2 } else { 1 };
            let h = s.h;
            let dense = |cols: usize, rows: usize| -> Result<Dense> {
                Ok(Dense {
                    cols,
                    rows,
                    bias: gpu.alloc(rows * 2)?,
                    weights: gpu.alloc(cols * rows * 2)?,
                    scale: None,
                })
            };
            let norm = || -> Result<Norm> {
                Ok(Norm {
                    weights: gpu.alloc(h * 2)?,
                    bias: gpu.alloc(h * 2)?,
                })
            };
            let blocks = (0..s.depth)
                .map(|_| -> Result<Block> {
                    Ok(Block {
                        norm: norm()?,
                        mlp: norm()?,
                        qk: dense(h, h * if muse { 2 } else { 3 })?,
                        value: muse.then(|| dense(h, h)).transpose()?,
                        proj: dense(h, h)?,
                        gate: (!muse).then(|| dense(h, s.inner)).transpose()?,
                        up: dense(h, s.inner)?,
                        down: dense(s.inner, h)?,
                    })
                })
                .collect::<Result<_>>()?;
            let projector = if muse { 4096 } else { 2048 };
            let second = if muse { 4096 } else { s.out };
            let tower = Tower {
                patch: dense(if muse { 1280 } else { 640 }, h)?,
                positions: muse.then(|| gpu.alloc(1024 * h * 2)).transpose()?,
                pre: norm()?,
                post: norm()?,
                blocks,
                merge: dense(h * 4, projector)?,
                middle: dense(projector, second)?,
                output: dense(second, s.out)?,
            };
            let bias = bf16::from_f32(0.125).to_bits();
            tower.output.bias.write(&vec![bias; s.out]);
            let im = Image {
                offset: 1,
                tokens: 0,
                h: 4,
                w: 36,
                frames: if muse { 2 } else { 1 },
                pool: if muse { 2 } else { 1 },
                lo: 0,
                hi: 0,
                content_h: 0,
                content_w: 0,
            };
            let pixels = gpu.alloc(4 * 36 * 3 * 196 * im.frames as usize)?;
            let out = tower.image(&gpu, DevicePlan::new(&gpu), s, &im, &pixels)?;
            let mut result = vec![0u16; out.len / 2];
            out.read(&mut result);
            assert_eq!(result.len(), s.out * if muse { 9 } else { 36 });
            assert!(result.iter().all(|&x| x == bias));
        }
        Ok(())
    }
}
