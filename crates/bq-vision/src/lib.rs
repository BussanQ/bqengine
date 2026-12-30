//! Bounded media decoding and expansion into the model's visual embedding spans.
//! Pixel data is never routed through a network client.
use anyhow::{bail, ensure, Context, Result};
use bq_core::{Family, Input, MediaKind, Part, Request};
use bq_tokenizer::{Codec, Rendered};
use image::{
    imageops::FilterType, DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage, RgbaImage,
};
use sha2::{Digest, Sha256};
use std::io::Cursor;

#[cfg(target_os = "macos")]
mod apple;
mod grid;

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub patches: u32,
    pub rgb_bytes: usize,
    pub pdf_pages: usize,
    pub video_frames: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            patches: 16384,
            rgb_bytes: 384 << 20,
            pdf_pages: 64,
            video_frames: 600,
        }
    }
}
impl Limits {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (4..=16384).contains(&self.patches) && self.patches % 4 == 0,
            "patch cap must be a multiple of four up to 16384"
        );
        ensure!(
            (1..=64).contains(&self.pdf_pages)
                && (2..=600).contains(&self.video_frames)
                && (1..=2usize << 30).contains(&self.rgb_bytes),
            "invalid media limits"
        );
        Ok(())
    }
}

#[derive(Debug)]
pub struct Span {
    pub offset: u32,
    pub tokens: u32,
    pub h: u32,
    pub w: u32,
    pub lo: u64,
    pub hi: u64,
    pub content_h: u32,
    pub content_w: u32,
    pub frames: u32,
    pub pool: u32,
}
struct Frame {
    span: Span,
    pixels: Vec<u8>,
}
impl Frame {
    fn new(
        w: u32,
        h: u32,
        content_w: u32,
        content_h: u32,
        frames: u32,
        pool: u32,
        pixels: Vec<u8>,
    ) -> Self {
        let mut hash = Sha256::new();
        for n in [w, h, content_w, content_h, frames, pool] {
            hash.update(n.to_le_bytes());
        }
        hash.update(&pixels);
        let digest = hash.finalize();
        let lo = u64::from_le_bytes(digest[..8].try_into().unwrap());
        let hi = u64::from_le_bytes(digest[8..16].try_into().unwrap());
        Self {
            span: Span {
                offset: 0,
                tokens: 0,
                h,
                w,
                lo,
                hi,
                content_h,
                content_w,
                frames,
                pool,
            },
            pixels,
        }
    }
}

fn decode(bytes: &[u8]) -> Result<DynamicImage> {
    ensure!(bytes.len() <= 32 << 20, "image exceeds 32 MiB");
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    ensure!(
        matches!(
            reader.format(),
            Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::Gif | ImageFormat::WebP)
        ),
        "unsupported image type"
    );
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(512 << 20);
    limits.max_image_width = Some(65536);
    limits.max_image_height = Some(65536);
    reader.limits(limits);
    let mut dec = reader.into_decoder()?;
    let (w, h) = dec.dimensions();
    ensure!(
        w > 0 && h > 0 && u64::from(w) * u64::from(h) <= 64 << 20,
        "excessive source image"
    );
    let orientation = dec.orientation()?;
    let mut image = DynamicImage::from_decoder(dec)?;
    image.apply_orientation(orientation);
    Ok(image)
}

fn composite(image: &RgbaImage, checker: bool) -> RgbImage {
    RgbImage::from_fn(image.width(), image.height(), |x, y| {
        let rgba = image.get_pixel(x, y);
        let a = rgba[3] as u32;
        let bg = if checker {
            if (x / 8 + y / 8) % 2 == 0 {
                204
            } else {
                153
            }
        } else {
            255
        };
        image::Rgb(std::array::from_fn(|i| {
            ((rgba[i] as u32 * a + bg * (255 - a) + 127) / 255) as u8
        }))
    })
}

// Pixtral uses area averaging even when rounding up to the next cell.
fn average(source: &RgbImage, w: u32, h: u32) -> RgbImage {
    let sx = source.width() as f64 / w as f64;
    let sy = source.height() as f64 / h as f64;
    RgbImage::from_fn(w, h, |x, y| {
        let (x0, x1) = (x as f64 * sx, (x + 1) as f64 * sx);
        let (y0, y1) = (y as f64 * sy, (y + 1) as f64 * sy);
        let mut sum = [0.; 3];
        for row in y0 as u32..(y1.ceil() as u32).min(source.height()) {
            let dy = y1.min((row + 1) as f64) - y0.max(row as f64);
            for col in x0 as u32..(x1.ceil() as u32).min(source.width()) {
                let dx = x1.min((col + 1) as f64) - x0.max(col as f64);
                for (v, &c) in sum.iter_mut().zip(&source.get_pixel(col, row).0) {
                    *v += dx * dy * c as f64;
                }
            }
        }
        image::Rgb(sum.map(|v| (v / (sx * sy)).round_ties_even() as u8))
    })
}

fn prepare(image: DynamicImage, family: Family, cap: u32, budget: usize) -> Result<Frame> {
    let (w, h) = (image.width(), image.height());
    ensure!(w > 0 && h > 0, "empty image");
    if family == Family::Inkling {
        let (x, y) = grid::inkling(w, h, cap);
        let (tw, th) = (x.div_ceil(40) * 40, y.div_ceil(40) * 40);
        ensure!(
            tw as usize * th as usize * 3 <= budget,
            "image exceeds memory budget"
        );
        let image = image.resize_exact(x, y, FilterType::Triangle).into_rgba8();
        let rgb = composite(&image, true);
        let mut padded = RgbImage::new(tw, th);
        image::imageops::replace(&mut padded, &rgb, 0, 0);
        return Ok(Frame::new(tw / 20, th / 20, x, y, 1, 1, padded.into_raw()));
    }
    let (patch, (x, y)) = match family {
        Family::Muse => (14, grid::nearest(w, h, 28, cap / 4)?),
        Family::Nemo => (14, grid::pixtral(w, h, cap)),
        Family::Flint => bail!("Flint is language only"),
        _ => (16, grid::qwen(w, h, cap)?),
    };
    ensure!(
        x as usize * y as usize * 3 <= budget,
        "image exceeds memory budget"
    );
    let rgb = if family == Family::Muse || !image.color().has_alpha() {
        image.into_rgb8()
    } else {
        composite(&image.into_rgba8(), false)
    };
    let pixels = if (x, y) == (w, h) {
        rgb
    } else if family == Family::Nemo {
        average(&rgb, x, y)
    } else {
        image::imageops::resize(
            &rgb,
            x,
            y,
            if family == Family::Muse {
                FilterType::Lanczos3
            } else {
                FilterType::CatmullRom
            },
        )
    };
    Ok(Frame::new(
        x / patch,
        y / patch,
        0,
        0,
        1,
        1,
        pixels.into_raw(),
    ))
}

pub struct Prepared {
    images: Vec<Frame>,
    videos: Vec<Vec<(f64, Frame)>>,
}

#[derive(Debug, Default)]
pub struct Embeddings {
    pub spans: Vec<Span>,
    pub pixels: Vec<u8>,
}

impl Embeddings {
    fn append(
        &mut self,
        mut frame: Frame,
        ids: &mut Vec<u32>,
        pad: u32,
        separator: Option<u32>,
    ) -> Result<()> {
        let s = &mut frame.span;
        let start = ids.len();
        let unit = 2 * s.pool;
        for row in 0..s.h / unit {
            if row > 0 {
                if let Some(v) = separator {
                    ids.push(v);
                }
            }
            ids.extend(std::iter::repeat_n(pad, (s.w / unit) as usize));
        }
        s.offset = start.try_into()?;
        s.tokens = (ids.len() - start).try_into()?;
        if self.pixels.is_empty() {
            self.pixels = frame.pixels;
        } else {
            self.pixels.extend_from_slice(&frame.pixels);
        }
        self.spans.push(frame.span);
        Ok(())
    }
}

impl Prepared {
    /// Normalize PDFs to text plus an image per page before template rendering.
    pub fn from_request(
        request: &mut Request,
        family: Family,
        enabled: bool,
        limits: Limits,
    ) -> Result<Self> {
        limits.validate()?;
        let mut media = Self {
            images: vec![],
            videos: vec![],
        };
        let mut left = limits.rgb_bytes;
        let mut pages = limits.pdf_pages;
        let mut pdf_bytes = 0usize;
        if let Input::Chat(messages) = &mut request.input {
            for msg in messages {
                let mut normalized = vec![];
                for part in std::mem::take(&mut msg.parts) {
                    if let Part::Media(m) = part {
                        ensure!(
                            enabled && family.images(),
                            "model opened without a vision tower"
                        );
                        match m.kind {
                            MediaKind::Image => {
                                let frame =
                                    prepare(decode(&m.data)?, family, limits.patches, left)?;
                                left -= frame.pixels.len();
                                media.images.push(frame);
                                normalized.push(Part::Media(m));
                            }
                            MediaKind::Pdf => {
                                pdf_bytes = pdf_bytes.saturating_add(m.data.len());
                                ensure!(pdf_bytes <= 64 << 20, "PDF payloads exceed 64 MiB");
                                #[cfg(target_os = "macos")]
                                {
                                    pages -= apple::pdf(&m.data, pages, |text, page| {
                                        let frame = prepare(page, family, limits.patches, left)?;
                                        left -= frame.pixels.len();
                                        media.images.push(frame);
                                        normalized.push(Part::Text(text));
                                        normalized.push(Part::Media(bq_core::Media {
                                            kind: MediaKind::Image,
                                            data: m.data.clone(),
                                        }));
                                        Ok(())
                                    })?;
                                }
                                #[cfg(not(target_os = "macos"))]
                                bail!("PDF input requires macOS");
                            }
                            MediaKind::Video => {
                                ensure!(family.video(), "video input requires Muse Glimmer");
                                #[cfg(target_os = "macos")]
                                {
                                    let video = apple::video(
                                        &m.data,
                                        limits.patches,
                                        left,
                                        limits.video_frames,
                                    )?;
                                    left -=
                                        video.iter().map(|(_, g)| g.pixels.len()).sum::<usize>();
                                    media.videos.push(video);
                                    normalized.push(Part::Media(m));
                                }
                                #[cfg(not(target_os = "macos"))]
                                bail!("video input requires macOS");
                            }
                        }
                    } else {
                        normalized.push(part);
                    }
                }
                msg.parts = normalized;
            }
        }
        Ok(media)
    }

    pub fn attach(self, rendered: &mut Rendered, codec: &Codec) -> Result<Embeddings> {
        self.expand(
            rendered,
            codec.family,
            |s| {
                codec
                    .token_id(s)
                    .with_context(|| format!("missing media token {s}"))
            },
            |s| codec.encode(s),
        )
    }

    fn expand(
        self,
        prompt: &mut Rendered,
        family: Family,
        id: impl Fn(&str) -> Result<u32>,
        encode: impl Fn(&str) -> Result<Vec<u32>>,
    ) -> Result<Embeddings> {
        let mut result = Embeddings::default();
        if self.images.is_empty() && self.videos.is_empty() {
            return Ok(result);
        }
        let image = match family {
            Family::Inkling => "<|unused_200054|>",
            Family::Muse => "<|patch|>",
            Family::Nemo => "[IMG]",
            _ => "<|image_pad|>",
        };
        let pad = id(image)?;
        let video = family.video().then(|| id("<|video|>")).transpose()?;
        let separator = (family == Family::Nemo)
            .then(|| id("[IMG_BREAK]"))
            .transpose()?;
        let mut images = self.images.into_iter();
        let mut videos = self.videos.into_iter();
        let mut expanded = Vec::with_capacity(prompt.ids.len());
        let head = prompt.head;
        let end = prompt.ids.len() - prompt.tail;
        for (i, &token) in prompt.ids.iter().enumerate() {
            if i == head {
                prompt.head = expanded.len();
            }
            if token == pad {
                let frame = images.next().context("extra image placeholder")?;
                if family == Family::Muse {
                    expanded.push(id("<|image_start|>")?);
                }
                result.append(frame, &mut expanded, pad, separator)?;
                match family {
                    Family::Muse => expanded.push(id("<|image_end|>")?),
                    Family::Nemo => expanded.push(id("[IMG_END]")?),
                    _ => {}
                }
            } else if Some(token) == video {
                let groups = videos.next().context("extra video placeholder")?;
                expanded.push(id("<|vid_start|>")?);
                for (j, (time, frame)) in groups.into_iter().enumerate() {
                    if j > 0 {
                        expanded.push(id("<|vid_frame_separator|>")?);
                    }
                    expanded.extend(encode(&format!("Time: {time:.1}s"))?);
                    result.append(frame, &mut expanded, token, None)?;
                }
                expanded.push(id("<|vid_end|>")?);
            } else {
                expanded.push(token);
            }
            ensure!(
                i < end || (token != pad && Some(token) != video),
                "media inside generation prompt"
            );
        }
        ensure!(
            images.len() == 0 && videos.len() == 0,
            "template dropped a media placeholder"
        );
        prompt.ids = expanded;
        Ok(result)
    }
}

#[cfg(test)]
mod tests;
