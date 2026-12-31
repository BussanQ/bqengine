// SPDX-License-Identifier: Apache-2.0
// Based on Splash 1.9.3 ops/Vision and ops/InklingVision.
//! Image towers consume the RGB grids prepared by bq-vision. The learned
//! projection produces token rows, never token ids.
mod dense;
mod weights;
mod windowed;
use crate::{
    abi::*,
    descriptor::{Descriptor, Layout},
    gpu::{Buf, Gpu},
    weights::Source,
    Image, Job, Options,
};
use anyhow::{ensure, Result};
use bq_core::Family;
use dense::DevicePlan;
use std::path::Path;
use weights::Tower;

#[derive(Clone, Copy)]
struct Shape {
    ink: bool,
    patch: usize,
    h: usize,
    inner: usize,
    depth: usize,
    out: usize,
}
impl Shape {
    fn new(s: Layout) -> Self {
        let ink = s.family == Family::Inkling;
        let (h, inner, depth) = match s.family {
            Family::Nemo => (2048, 6144, 30),
            Family::Muse => (1536, 8960, 50),
            Family::Inkling => (1024, 4096, 23),
            _ => (1152, 4304, 27),
        };
        Self {
            ink,
            patch: s.patch() as usize,
            h,
            inner,
            depth,
            out: s.hidden,
        }
    }
}

enum Model {
    Grid(Tower),
    Windowed(windowed::Tower),
}

pub(crate) struct Vision {
    shape: Shape,
    model: Model,
    plan: DevicePlan,
}
pub(crate) fn check_weights(root: &Path, format: &str, layout: Layout) -> Result<()> {
    if format == "none" {
        return Ok(());
    }
    let src = Source::open(&root.join("vision"), format == "gguf")?;
    let shape = Shape::new(layout);
    if matches!(layout.family, Family::Muse | Family::Nemo) {
        windowed::Tower::load(
            &weights::Headers,
            &src,
            shape,
            layout.family == Family::Muse,
        )?;
    } else {
        Tower::load(&weights::Headers, &src, shape)?;
    }
    Ok(())
}

impl Vision {
    pub fn open(gpu: &Gpu, d: &Descriptor, o: &Options) -> Result<Option<Self>> {
        if d.vision == "none" {
            return Ok(None);
        }
        let source = Source::open(&Path::new(&o.root).join("vision"), d.vision == "gguf")?;
        let shape = Shape::new(d.shape);
        let model = if matches!(d.shape.family, Family::Muse | Family::Nemo) {
            Model::Windowed(windowed::Tower::load(
                gpu,
                &source,
                shape,
                d.shape.family == Family::Muse,
            )?)
        } else {
            Model::Grid(Tower::load(gpu, &source, shape)?)
        };
        Ok(Some(Self {
            shape,
            model,
            plan: DevicePlan::new(gpu),
        }))
    }

    pub fn encode(&self, gpu: &Gpu, job: &Job) -> Result<Vec<Buf>> {
        let mut start = 0;
        let mut out = vec![];
        for image in &job.images {
            let bytes = (image.h * image.w * image.frames) as usize * self.shape.patch.pow(2) * 3;
            let rgb = gpu.upload(&job.pixels[start..start + bytes])?;
            let embedding = self.image(gpu, image, &rgb)?;
            out.push(embedding);
            start += bytes;
        }
        Ok(out)
    }

    fn image(&self, gpu: &Gpu, im: &Image, pixels: &Buf) -> Result<Buf> {
        let (s, plan) = (self.shape, self.plan);
        let t = match &self.model {
            Model::Grid(t) => t,
            Model::Windowed(t) => return t.image(gpu, plan, s, im, pixels),
        };
        let h = s.h;
        let patches = im.h as usize * im.w as usize;
        let n = patches + usize::from(s.ink);
        let merged = patches / 4;
        let rows = n.next_multiple_of(64);
        let keys = n.next_multiple_of(128);
        let dim = h / 16;
        let q = dim.next_multiple_of(16);
        let grid = VisionGridParams {
            grid_height: im.h,
            grid_width: im.w,
        };
        let patch = gpu.alloc(rows * t.patch.cols * 2)?;
        let cos = gpu.alloc(n * dim * 4)?;
        let sin = gpu.alloc(n * dim * 4)?;
        let hidden = gpu.alloc(rows * h * 4)?;
        let norm = gpu.alloc(rows.max(merged.next_multiple_of(64) * 4) * h * 2)?;
        let qkv = gpu.alloc((3 * rows).max(merged.next_multiple_of(64) * 4) * h * 2)?;
        let inner = gpu.alloc(rows * s.inner.next_multiple_of(64) * 2)?;
        let query = gpu.alloc(16 * keys * q * 2)?;
        let key = gpu.alloc(16 * keys * q * 2)?;
        let value = gpu.alloc(16 * keys * dim * 2)?;
        let context = gpu.alloc(rows * h * 2)?;
        let embeddings = gpu.alloc(merged * s.out * 2)?;
        let epsilon = if s.ink { 1e-5 } else { 1e-6 };
        let prepare = if s.ink {
            "inkling_vision_qkv_prepare"
        } else {
            "vision_qkv_prepare"
        };
        gpu.run(|p| {
            if let Some(class) = &t.class {
                let params = InklingPatchifyParams {
                    grid_width: im.w,
                    content_height: if im.content_h == 0 {
                        im.h * 20
                    } else {
                        im.content_h
                    },
                    content_width: if im.content_w == 0 {
                        im.w * 20
                    } else {
                        im.content_w
                    },
                };
                p.call(
                    "inkling_vision_patchify",
                    patches,
                    256,
                    &[pixels, &patch],
                    &params,
                )?;
                p.call(
                    "inkling_vision_prepare_positions",
                    n,
                    256,
                    &[&t.position, class, &hidden, &cos, &sin],
                    &grid,
                )?;
            } else {
                p.call("vision_patchify", patches, 256, &[pixels, &patch], &grid)?;
                p.call(
                    "vision_prepare_positions",
                    n,
                    256,
                    &[&t.position, &hidden, &cos, &sin],
                    &grid,
                )?;
            }
            plan.linear(p, patches, &patch, &t.patch, &hidden, "_residual")?;
            if let Some(pre) = &t.pre {
                pre.layer(p, n, &hidden, &hidden, epsilon, true)?;
            }
            for block in &t.blocks {
                block.norm1.layer(p, n, &hidden, &norm, epsilon, false)?;
                plan.linear(p, n, &norm, &block.qkv, &qkv, "")?;
                p.call(
                    prepare,
                    keys,
                    256,
                    &[&qkv, &cos, &sin, &query, &key, &value],
                    &VisionQkvParams {
                        tokens: n as u32,
                        padded_tokens: keys as u32,
                    },
                )?;
                plan.attention(p, n, 16, dim, [&query, &key, &value, &context])?;
                plan.linear(p, n, &context, &block.proj, &hidden, "_residual")?;
                block.norm2.layer(p, n, &hidden, &norm, epsilon, false)?;
                plan.linear(
                    p,
                    n,
                    &norm,
                    &block.up,
                    &inner,
                    if s.ink { "_gelu_erf" } else { "_gelu_tanh" },
                )?;
                plan.linear(p, n, &inner, &block.down, &hidden, "_residual")?;
            }
            if let Some(post) = &t.post {
                post.layer(p, n, &hidden, &norm, epsilon, false)?;
            } else {
                p.call(
                    "inkling_vision_patch_rows",
                    patches,
                    256,
                    &[&hidden, &norm],
                    &(),
                )?;
            }
            plan.linear(p, merged, &norm, &t.up, &qkv, "_gelu_erf")?;
            plan.linear(p, merged, &qkv, &t.down, &embeddings, "")
        })?;
        Ok(embeddings)
    }
}

pub(crate) fn validate(j: &Job, s: Layout, o: &Options, enabled: bool) -> Result<()> {
    ensure!(enabled || j.images.is_empty(), "no vision weights loaded");
    let (mut end, mut bytes) = (0u64, 0u64);
    for im in &j.images {
        let (h, w) = (u64::from(im.h), u64::from(im.w));
        let unit = 2 * u64::from(im.pool);
        let p = u64::from(s.patch());
        let image = im.frames == 1 && im.pool == 1;
        let video = s.family == Family::Muse && im.frames == 2 && im.pool == 2;
        ensure!(
            (image || video)
                && h >= unit
                && w >= unit
                && h % unit == 0
                && w % unit == 0
                && h * w <= u64::from(o.patch_limit.min(16384))
                && u64::from(im.content_w) <= w * p
                && u64::from(im.content_h) <= h * p,
            "invalid grid or image exceeds patch budget"
        );
        let count = h / unit * (w / unit)
            + if s.family == Family::Nemo {
                h / unit - 1
            } else {
                0
            };
        ensure!(
            u64::from(im.tokens) == count && u64::from(im.offset) >= end,
            "invalid image token span"
        );
        end = u64::from(im.offset) + count;
        ensure!(end <= j.prompt.len() as u64, "image span outside prompt");
        bytes += h * w * p * p * 3 * u64::from(im.frames);
    }
    ensure!(
        bytes == j.pixels.len() as u64 && bytes <= o.video_bytes,
        "incorrect RGB byte count"
    );
    Ok(())
}

/// Text positions resume at the maximum merged image axis. Draft positions
/// remain the ordinary logical token indices.
pub(crate) fn position(family: Family, images: &[Image], at: usize) -> [u32; 3] {
    if !family.is_qwen() {
        return [at as u32; 3];
    }
    let mut skipped = 0;
    for im in images {
        let begin = im.offset as usize;
        if at < begin {
            break;
        }
        let h = im.h / (2 * im.pool);
        let w = im.w / (2 * im.pool);
        if at < begin + im.tokens as usize {
            let v = (at - begin) as u32;
            let start = im.offset - skipped;
            return [start, start + v / w, start + v % w];
        }
        skipped += im.tokens - h.max(w);
    }
    [at as u32 - skipped; 3]
}

/// Pixtral includes one text separator between consecutive rows of
/// patch tokens. Copy the embedding spans on either side independently.
pub(crate) fn runs(
    im: &Image,
    row_breaks: bool,
    from: usize,
    to: usize,
) -> impl Iterator<Item = (usize, usize, usize)> {
    let cols = (im.w / (2 * im.pool)) as usize;
    let (count, width) = if row_breaks {
        ((im.h / (2 * im.pool)) as usize, cols)
    } else {
        (1, im.tokens as usize)
    };
    let offset = im.offset as usize;
    (0..count).filter_map(move |i| {
        let begin = offset + i * (width + 1);
        let start = begin.max(from);
        let stop = (begin + width).min(to);
        (stop > start).then(|| (i * width + start - begin, start - from, stop - start))
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn malformed_visual_patch_fails_before_device_creation() -> anyhow::Result<()> {
        use safetensors::tensor::{serialize, Dtype, TensorView};
        let root = tempfile::tempdir()?;
        let dir = root.path().join("vision");
        std::fs::create_dir(&dir)?;
        let tensor = TensorView::new(Dtype::BF16, vec![1, 1], &[0, 0])?;
        let key = "visual.patch_embed.proj.weight";
        std::fs::write(
            dir.join("model.safetensors"),
            serialize([(key, tensor)], None)?,
        )?;
        let layout = crate::descriptor::Layout::for_family(bq_core::Family::Qwen4);
        let err = super::check_weights(root.path(), "safetensors", layout).unwrap_err();
        assert!(format!("{err:#}").contains(key));
        Ok(())
    }

    use super::*;
    #[test]
    fn pixtral_skips_row_separators_even_at_chunk_start() {
        let im = Image {
            offset: 2,
            tokens: 11,
            h: 6,
            w: 6,
            pool: 1,
            frames: 1,
            lo: 0,
            hi: 0,
            content_h: 0,
            content_w: 0,
        };
        assert_eq!(
            runs(&im, true, 0, 16).collect::<Vec<_>>(),
            [(0, 2, 3), (3, 6, 3), (6, 10, 3)]
        );
        assert_eq!(
            runs(&im, true, 5, 12).collect::<Vec<_>>(),
            [(3, 1, 3), (6, 5, 2)]
        );
        assert_eq!(runs(&im, true, 7, 8).collect::<Vec<_>>(), [(4, 0, 1)]);
    }
}
