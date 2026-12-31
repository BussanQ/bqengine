//! The tensor plan is shared between header-only validation and loading.
//! It only borrows ranges of mapped files and never allocates a GPU buffer.
pub(crate) mod prism;
mod source;
pub(crate) use source::trellis as oqh;
#[cfg(target_os = "macos")]
mod trellis;
use crate::descriptor::{DraftLayout, Layout};
use anyhow::{ensure, Context, Result};
pub(crate) use source::{Encoding, Rows, Source};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Format {
    pub name: &'static str,
    pub ggml: u32,
    pub block: usize,
    pub bytes: usize,
    pub first: usize,
    pub second: usize,
    pub meta: usize,
    pub groups: usize,
}
include!(concat!(env!("OUT_DIR"), "/formats.rs"));

#[cfg(target_os = "macos")]
pub(crate) type ProjectionFormats = [bool; FORMATS.len()];

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    F32,
    Bf16,
    Planes,
    Trellis,
    Draft,
    Embedding,
}

pub(crate) struct Section<'a> {
    pub parts: Vec<Rows<'a>>,
    pub mode: Mode,
    pub cols: usize,
    pub rows: usize,
}

#[derive(Default)]
pub(crate) struct Block<'a>(BTreeMap<String, Section<'a>>);
pub(crate) struct Plan<'a> {
    pub rotation: Option<prism::Rotation>,
    pub head: Block<'a>,
    pub layers: Vec<Block<'a>>,
}

impl<'a> Block<'a> {
    fn add(&mut self, name: &str, mode: Mode, tensor: Rows<'a>) -> Result<()> {
        self.gather(name, mode, vec![tensor])
    }
    fn gather(&mut self, name: &str, mode: Mode, parts: Vec<Rows<'a>>) -> Result<()> {
        let first = parts.first().context("empty weight section")?;
        let cols = first.cols;
        let rows = parts
            .iter()
            .try_fold(0usize, |a, p| a.checked_add(p.rows))
            .context("row count overflow")?;
        ensure!(
            parts.iter().all(|p| p.cols == cols),
            "{name}: inconsistent input dimensions"
        );
        let mode = if matches!(first.encoding, Encoding::Trellis(_)) {
            ensure!(
                mode == Mode::Planes
                    && cols % 64 == 0
                    && parts
                        .iter()
                        .all(|p| p.rows % 128 == 0 && p.encoding == first.encoding),
                "invalid trellis projection {name}"
            );
            Mode::Trellis
        } else {
            mode
        };
        if matches!(mode, Mode::Planes | Mode::Draft | Mode::Embedding) {
            ensure!(
                parts.iter().all(|p| p.encoding == first.encoding),
                "{name}: mixed quantization inside a packed tensor"
            );
            let id = first.encoding.packed(cols)? as usize;
            ensure!(
                cols % FORMATS[id].block == 0 && cols % 64 == 0,
                "{name}: invalid packed row width"
            );
            if mode == Mode::Draft {
                ensure!(
                    first.encoding == Encoding::Bf16 && rows % 64 == 0,
                    "{name}: unsupported draft projection"
                );
            }
        }
        ensure!(
            self.0
                .insert(
                    name.to_owned(),
                    Section {
                        parts,
                        mode,
                        cols,
                        rows
                    }
                )
                .is_none(),
            "duplicate weight section {name}"
        );
        Ok(())
    }
}

pub(crate) fn draft<'a>(s: &'a Source, t: Layout, d: &DraftLayout) -> Result<Plan<'a>> {
    let mut head = Block::default();
    let mut layers = Vec::with_capacity(d.layers);
    let h = t.hidden;
    let get = |key: &str, dims: &[usize]| -> Result<Rows<'a>> {
        let tensor = s.tensor(key, dims)?;
        ensure!(
            tensor.encoding == Encoding::Bf16,
            "{key}: expected BF16 draft"
        );
        Ok(tensor)
    };
    for i in 0..d.layers {
        let mut b = Block::default();
        let take = |key: &str, dims: &[usize]| get(&format!("layers.{i}.{key}"), dims);
        for key in ["input_layernorm", "post_attention_layernorm"] {
            b.add(key, Mode::Bf16, take(&format!("{key}.weight"), &[h])?)?;
        }
        for key in ["attention_conv", "mlp_conv"] {
            b.add(
                key,
                Mode::Bf16,
                take(&format!("{key}.base_kernel"), &[h, 2, 2])?,
            )?;
            b.add(
                &format!("{key}_proj"),
                Mode::Draft,
                take(&format!("{key}.kernel_projection.weight"), &[h, h / 4])?,
            )?;
        }
        let (q, kv) = (d.query * 128, d.kv * 128);
        b.gather(
            "qkv",
            Mode::Draft,
            vec![
                take("self_attn.q_proj.weight", &[h, q])?,
                take("self_attn.k_proj.weight", &[h, kv])?,
                take("self_attn.v_proj.weight", &[h, kv])?,
            ],
        )?;
        for key in ["q_norm", "k_norm"] {
            b.add(
                key,
                Mode::Bf16,
                take(&format!("self_attn.{key}.weight"), &[128])?,
            )?;
        }
        b.add(
            "out",
            Mode::Draft,
            take("self_attn.o_proj.weight", &[q, h])?,
        )?;
        for (key, cols, rows) in [
            ("gate", h, d.inner),
            ("up", h, d.inner),
            ("down", d.inner, h),
        ] {
            b.add(
                key,
                Mode::Draft,
                take(&format!("mlp.{key}_proj.weight"), &[cols, rows])?,
            )?;
        }
        layers.push(b);
    }
    head.add("fc", Mode::Draft, get("fc.weight", &[h * d.taps.len(), h])?)?;
    for key in ["hidden_norm", "norm"] {
        head.add(key, Mode::Bf16, get(&format!("{key}.weight"), &[h])?)?;
    }
    head.add(
        "selector",
        Mode::Draft,
        get("candidate_selector.hidden_projection.weight", &[h, 256])?,
    )?;
    for key in ["predecessor", "successor"] {
        head.add(
            key,
            Mode::Bf16,
            get(
                &format!("candidate_selector.{key}_codebook"),
                &[256, t.vocab],
            )?,
        )?;
    }
    if s.has("mask_embedding") {
        head.add("mask", Mode::Bf16, get("mask_embedding", &[h])?)?;
    }
    Ok(Plan {
        head,
        layers,
        rotation: None,
    })
}

mod target;
pub(crate) use target::target;

#[cfg(target_os = "macos")]
mod upload;
#[cfg(target_os = "macos")]
pub(crate) use upload::{nvfp4, Layer, Model, Weight};

/// Nano checkpoints name physical blocks. Dense and expert feed-forward
/// branches count as separate layers only in the draft configuration.
pub(crate) fn nemo_block(i: usize) -> (bool, bool, bool) {
    let bit = 1u64 << i;
    let mixture = bit & 0x0037_7BDE_F7B8 != 0;
    (
        bit & 0x0011_0842_1088 != 0,
        mixture,
        mixture || bit & 0x00C0_0000_0003 != 0,
    )
}
#[cfg(all(test, target_os = "macos"))]
pub(crate) use upload::shapes;

#[cfg(target_os = "macos")]
pub(crate) mod adapter;
#[cfg(target_os = "macos")]
pub(crate) mod experts;
