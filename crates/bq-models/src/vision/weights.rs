// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 VisionLoader, VisionPreparation and InklingVision.
use super::{
    dense::{Dense, Norm},
    Shape,
};
use crate::{
    gpu::{Buf, Gpu},
    weights::{Encoding, Source},
};
use anyhow::{ensure, Context, Result};
use half::{bf16, f16};

/// Use the same tower description for Model::check_weights and upload.
/// Checking a shard never creates a Metal device or decodes its pixels.
pub(super) trait Destination {
    type Buffer: Clone;
    const READ: bool;
    fn alloc(&self, bytes: usize) -> Result<Self::Buffer>;
    fn upload(&self, data: &[u16]) -> Result<Self::Buffer>;
    fn copy(&self, dst: &Self::Buffer, offset: usize, data: &[u16]);
}

pub(super) struct Headers;
impl Destination for Headers {
    type Buffer = ();
    const READ: bool = false;
    fn alloc(&self, _: usize) -> Result<()> {
        Ok(())
    }
    fn upload(&self, _: &[u16]) -> Result<()> {
        Ok(())
    }
    fn copy(&self, _: &(), _: usize, _: &[u16]) {}
}

impl Destination for Gpu {
    type Buffer = Buf;
    const READ: bool = true;
    fn alloc(&self, bytes: usize) -> Result<Buf> {
        Gpu::alloc(self, bytes)
    }
    fn upload(&self, data: &[u16]) -> Result<Buf> {
        Gpu::upload(self, data)
    }
    fn copy(&self, dst: &Buf, offset: usize, data: &[u16]) {
        dst.write_at(offset, data);
    }
}

pub(super) struct Layer<T> {
    pub norm1: Norm<T>,
    pub norm2: Norm<T>,
    pub qkv: Dense<T>,
    pub proj: Dense<T>,
    pub up: Dense<T>,
    pub down: Dense<T>,
}
pub(super) struct Tower<T = Buf> {
    pub patch: Dense<T>,
    pub position: T,
    pub class: Option<T>,
    pub pre: Option<Norm<T>>,
    pub post: Option<Norm<T>>,
    pub blocks: Vec<Layer<T>>,
    pub up: Dense<T>,
    pub down: Dense<T>,
}

pub(super) struct Loader<'a, D: Destination> {
    pub(super) gpu: &'a D,
    pub(super) src: &'a Source,
    pub(super) shape: Shape,
    pub(super) root: &'static str,
}

impl<D: Destination> Loader<'_, D> {
    pub(super) fn tensor(&self, gguf: &str, st: &str) -> String {
        if self.src.gguf() {
            gguf.to_owned()
        } else {
            format!("{}{st}", self.root)
        }
    }

    pub(super) fn values(&self, key: &str, n: usize) -> Result<Vec<u16>> {
        let t = self.src.tensor(key, self.src.dims(key)?)?;
        ensure!(
            t.cols * t.rows == n,
            "unexpected vision tensor size for {key}"
        );
        if !D::READ {
            return Ok(Vec::new());
        }
        let v: Vec<u16> = match t.encoding {
            Encoding::Bf16 => t
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect(),
            Encoding::F16 => t
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_f32(f16::from_le_bytes([b[0], b[1]]).to_f32()).to_bits())
                .collect(),
            _ => t
                .floats()?
                .into_iter()
                .map(|x| bf16::from_f32(x).to_bits())
                .collect(),
        };
        ensure!(
            v.iter().all(|x| x & 0x7f80 != 0x7f80),
            "non-finite vision tensor {key}"
        );
        Ok(v)
    }
    pub(super) fn matrix(&self, key: &str, cols: usize, rows: usize) -> Result<Vec<u16>> {
        if let Some(x) = self.src.vision_matrix(key, cols, rows, D::READ)? {
            return Ok(x.into_iter().map(|v| bf16::from_f32(v).to_bits()).collect());
        }
        ensure!(
            self.src.dims(key)? == [cols, rows],
            "wrong vision dimensions for {key}"
        );
        self.values(key, cols * rows)
    }
    pub(super) fn vector(&self, name: &str, n: usize, pad: usize) -> Result<D::Buffer> {
        let mut v = self.values(name, n)?;
        if D::READ {
            v.resize(pad, 0);
        }
        self.gpu.upload(&v)
    }
    pub(super) fn norm(&self, name: &str) -> Result<Norm<D::Buffer>> {
        let h = self.shape.h;
        Ok(Norm {
            weights: self.vector(&format!("{name}.weight"), h, h)?,
            bias: self.vector(&format!("{name}.bias"), h, h)?,
        })
    }
    pub(super) fn dense(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
        bias: bool,
        scale: Option<&str>,
    ) -> Result<Dense<D::Buffer>> {
        let (p, q) = (cols.next_multiple_of(64), rows.next_multiple_of(64));
        let key = format!("{name}.weight");
        let weights = self.gpu.alloc(p * q * 2)?;
        let values = self.matrix(&key, cols, rows)?;
        if p == cols {
            self.gpu.copy(&weights, 0, &values);
        } else {
            for (i, row) in values.chunks_exact(cols).enumerate() {
                self.gpu.copy(&weights, i * p * 2, row);
            }
        }
        let bias = if bias {
            self.vector(&format!("{name}.bias"), rows, q)?
        } else {
            self.gpu.alloc(q * 2)?
        };
        let scale = scale.map(|k| self.vector(k, rows, q)).transpose()?;
        Ok(Dense {
            cols: p,
            rows: q,
            weights,
            bias,
            scale,
        })
    }
    fn patch(&self) -> Result<Dense<D::Buffer>> {
        let s = self.shape;
        let frames = if s.ink { 1 } else { 2 };
        let pixels = s.patch * s.patch;
        let cols = 3 * frames * pixels;
        let key = self.tensor(
            "v.patch_embd.weight",
            if s.ink {
                "embeddings.patch_embedding.weight"
            } else {
                "patch_embed.proj.weight"
            },
        );
        let padded = if s.ink { 1280 } else { 1536 };
        let mut ordered = vec![0u16; if D::READ { s.h * padded } else { 0 }];
        let planar = self.src.gguf();
        let channels_last = !planar && self.src.dims(&key)?.first() == Some(&3);
        for frame in 0..if planar { frames } else { 1 } {
            let name = if frame == 0 {
                key.clone()
            } else {
                format!("{key}.{frame}")
            };
            let width = if planar { 3 * pixels } else { cols };
            let values = self.values(&name, s.h * width)?;
            for (dest, row) in ordered
                .chunks_exact_mut(padded)
                .zip(values.chunks_exact(width))
            {
                if planar {
                    for channel in 0..3 {
                        let start = (channel * frames + frame) * pixels;
                        dest[start..start + pixels]
                            .copy_from_slice(&row[channel * pixels..(channel + 1) * pixels]);
                    }
                } else if channels_last {
                    for c in 0..cols {
                        dest[c] = row[(c % (pixels * frames)) * 3 + c / (pixels * frames)];
                    }
                } else {
                    dest[..cols].copy_from_slice(row);
                }
            }
        }
        let bias = if s.ink {
            self.gpu.alloc(s.h * 2)?
        } else {
            self.vector(
                &self.tensor("v.patch_embd.bias", "patch_embed.proj.bias"),
                s.h,
                s.h,
            )?
        };
        Ok(Dense {
            cols: padded,
            rows: s.h,
            weights: self.gpu.upload(&ordered)?,
            bias,
            scale: None,
        })
    }

    fn block(&self, i: usize) -> Result<Layer<D::Buffer>> {
        let s = self.shape;
        let h = s.h;
        let release = self.root.ends_with("backbone.");
        let name = |gg: &str, q: &str, ink: &str, raw: &str| {
            let source = if s.ink {
                format!("layers.{i}.{}", if release { raw } else { ink })
            } else {
                format!("blocks.{i}.{q}")
            };
            self.tensor(&format!("v.blk.{i}.{gg}"), &source)
        };
        let norm1 = self.norm(&name("ln1", "norm1", "layernorm_before", "ln_1"))?;
        let norm2 = self.norm(&name("ln2", "norm2", "layernorm_after", "ln_2"))?;
        let qkv = if s.ink {
            let weights = self.gpu.alloc(3 * h * h * 2)?;
            let bias = self.gpu.alloc(3 * h * 2)?;
            for (i, key) in ["q", "k", "v"].iter().enumerate() {
                let st = format!("self_attn.{key}_proj");
                let k = name(&format!("attn_{key}"), "", &st, &st);
                self.gpu.copy(
                    &weights,
                    i * h * h * 2,
                    &self.matrix(&format!("{k}.weight"), h, h)?,
                );
                self.gpu
                    .copy(&bias, i * h * 2, &self.values(&format!("{k}.bias"), h)?);
            }
            Dense {
                cols: h,
                rows: 3 * h,
                weights,
                bias,
                scale: None,
            }
        } else {
            self.dense(&name("attn_qkv", "attn.qkv", "", ""), h, 3 * h, true, None)?
        };
        let scale1 = name("ls1.weight", "", "lambda_1", "ls_1.gamma");
        let scale2 = name("ls2.weight", "", "lambda_2", "ls_2.gamma");
        let proj = self.dense(
            &name(
                "attn_out",
                "attn.proj",
                "self_attn.out_proj",
                "self_attn.out_proj",
            ),
            h,
            h,
            true,
            s.ink.then_some(scale1.as_str()),
        )?;
        let up = self.dense(
            &name("ffn_up", "mlp.linear_fc1", "mlp.fc1", "mlp.c_fc"),
            h,
            s.inner,
            true,
            None,
        )?;
        let down = self.dense(
            &name("ffn_down", "mlp.linear_fc2", "mlp.fc2", "mlp.c_proj"),
            s.inner,
            h,
            true,
            s.ink.then_some(scale2.as_str()),
        )?;
        Ok(Layer {
            norm1,
            norm2,
            qkv,
            proj,
            up,
            down,
        })
    }
}

impl<T: Clone> Tower<T> {
    pub fn load<D: Destination<Buffer = T>>(gpu: &D, src: &Source, s: Shape) -> Result<Self> {
        let root = if src.gguf() {
            ""
        } else {
            let suffix = if s.ink {
                "embeddings.patch_embedding.weight"
            } else {
                "patch_embed.proj.weight"
            };
            [
                "vision_tower.",
                "model.visual.",
                "visual.",
                "model.vision_tower.",
                "model.visual.backbone.",
                "vision_tower.backbone.",
            ]
            .into_iter()
            .find(|r| src.has(&format!("{r}{suffix}")))
            .context("missing patch embedding")?
        };
        let mut read = Loader {
            gpu,
            src,
            shape: s,
            root,
        };
        let patch = read.patch()?;
        let (post, pre, class, position);
        let (h, merged) = (s.h, s.h * 4);
        if s.ink {
            post = None;
            pre = Some(read.norm(&read.tensor(
                "v.pre_ln",
                if root.ends_with("backbone.") {
                    "ln_pre"
                } else {
                    "pre_layernorm"
                },
            ))?);
            let mut cls = read.values(
                &read.tensor("v.class_embd", "embeddings.class_embedding"),
                h,
            )?;
            cls.extend(read.values(
                &read.tensor(
                    "v.class_position_embd.weight",
                    "embeddings.cls_position_embedding",
                ),
                h,
            )?);
            class = Some(gpu.upload(&cls)?);
            let pos = read.tensor("v.position_embd.weight", "embeddings.position_embedding");
            position = read.vector(
                &if src.has(&pos) {
                    pos
                } else {
                    format!("{pos}.weight")
                },
                1024 * h,
                1024 * h,
            )?;
        } else {
            pre = None;
            class = None;
            post = Some(read.norm(&read.tensor("v.post_ln", "merger.norm"))?);
            position = read.vector(
                &read.tensor("v.position_embd.weight", "pos_embed.weight"),
                2304 * h,
                2304 * h,
            )?;
        }
        let blocks = (0..s.depth)
            .map(|i| read.block(i))
            .collect::<Result<Vec<_>>>()?;
        let names = if !s.ink {
            ("mm.0", "merger.linear_fc1", "merger.linear_fc2")
        } else if let Some(short) = root.strip_suffix("backbone.") {
            read.root = short;
            ("mm.1", "proj_in", "proj_out")
        } else {
            ("mm.1", "merger.linear_1", "merger.linear_2")
        };
        let up = read.dense(&read.tensor(names.0, names.1), merged, merged, !s.ink, None)?;
        let down = read.dense(&read.tensor("mm.2", names.2), merged, s.out, !s.ink, None)?;
        Ok(Self {
            patch,
            position,
            class,
            pre,
            post,
            blocks,
            up,
            down,
        })
    }
}
