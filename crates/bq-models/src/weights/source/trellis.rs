// SPDX-License-Identifier: Apache-2.0
// Rust port of Splash 1.9.3 OqhImage and SafetensorsCheckpoint. Tile
// ordering follows FITQ 1.0 sections 6.1–6.3, Morrowmake, CC BY 4.0.
// See native/THIRD_PARTY_NOTICES for attribution and license links.
//! A v2 checkpoint keeps signs, row scales, and interleaved code words
//! in separate tensors. Keep the four views mapped until their upload.
use super::{Checkpoint, Dtype, Entry};
use crate::descriptor::Layout;
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::collections::HashMap;

fn module(name: &str, shape: Layout) -> Option<(&str, &str)> {
    let path = name.strip_prefix("language_model.").unwrap_or(name);
    let (number, part) = path.strip_prefix("model.layers.")?.split_once('.')?;
    let i = number.parse::<usize>().ok()?;
    if i >= shape.layers || number != i.to_string() {
        return None;
    }
    let valid = match part {
        "mlp.switch_mlp.gate_up_proj"
        | "mlp.switch_mlp.down_proj"
        | "mlp.shared_expert.gate_up_proj"
        | "mlp.shared_expert.down_proj" => true,
        "ple.key_proj" | "ple.value_proj" => i == 1,
        "self_attn.q_proj"
        | "self_attn.k_proj"
        | "self_attn.v_proj"
        | "self_attn.o_proj"
        | "self_attn.indexer.index_qk_proj" => i % 4 == 3,
        "linear_attn.in_proj_qkv" | "linear_attn.in_proj_z" | "linear_attn.out_proj" => i % 4 != 3,
        _ => false,
    };
    valid.then_some((&name[..name.len() - part.len()], part))
}

pub(crate) fn manifest(config: &Value, shape: Layout) -> Result<HashMap<String, u32>> {
    let Some(block) = config.get("omlx_oqh") else {
        return Ok(HashMap::new());
    };
    ensure!(
        shape.hyper() && block["version"] == 2,
        "oQh v2 requires a Qwen4-family model"
    );
    let entries = block["tensors"]
        .as_object()
        .filter(|o| !o.is_empty())
        .context("missing oQh tensors")?;
    let mut codes = HashMap::new();
    for (name, t) in entries {
        let (prefix, path) =
            module(name, shape).with_context(|| format!("invalid oQh module {name}"))?;
        let code = match t["code"].as_str().unwrap_or_default() {
            "t2" => 16,
            "t2p5" => 20,
            "t3" => 24,
            "t3p5" => 28,
            "t4" => 32,
            "t5" => 40,
            "t6" => 48,
            _ => bail!("invalid oQh code for {name}"),
        };
        let group: &[&str] = match path {
            "self_attn.q_proj" | "self_attn.k_proj" | "self_attn.v_proj" => {
                &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
            }
            "linear_attn.in_proj_qkv" | "linear_attn.in_proj_z" => {
                &["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]
            }
            _ if path.starts_with("mlp.") => &[
                "mlp.switch_mlp.gate_up_proj",
                "mlp.switch_mlp.down_proj",
                "mlp.shared_expert.gate_up_proj",
                "mlp.shared_expert.down_proj",
            ],
            _ => &[],
        };
        ensure!(
            group
                .iter()
                .all(|s| entries.contains_key(&format!("{prefix}{s}"))),
            "incomplete oQh projection group at {name}"
        );
        codes.insert(name.clone(), code);
    }
    Ok(codes)
}

#[derive(Clone)]
pub(super) struct Projection {
    pub code: u32,
    pub columns: usize,
    pub rows: usize,
    pub experts: usize,
    words: Entry,
    scales: Entry,
    input: Entry,
    output: Entry,
}

impl Checkpoint {
    pub(super) fn check_trellis(&mut self, config: &Value, shape: Layout) -> Result<()> {
        let listed = manifest(config, shape)?;
        let namespace = listed
            .keys()
            .next()
            .map(|k| k.starts_with("language_model."));
        for key in self.entries.keys() {
            if let Some(mlx) = namespace {
                let shadow = if mlx {
                    "model."
                } else {
                    "language_model.model."
                };
                ensure!(
                    !key.starts_with(&format!("{shadow}layers."))
                        && !key.starts_with(&format!("{shadow}embed_tokens."))
                        && !key.starts_with("model.language_model."),
                    "ambiguous oQh namespace: {key}"
                );
            }
            let Some((name, suffix)) = key.rsplit_once('.') else {
                continue;
            };
            ensure!(
                !suffix.starts_with("oqh_"),
                "unsupported oQh v1 tensor {key}"
            );
            if listed.contains_key(name) {
                ensure!(
                    matches!(suffix, "tq_words" | "tq_isign" | "tq_osign" | "tq_rscale"),
                    "unexpected oQh tensor {key}"
                );
            } else {
                ensure!(!suffix.starts_with("tq_"), "undeclared oQh tensor {key}");
            }
            if let Some((module, _)) = key.split_once("_weight_") {
                ensure!(
                    !listed.contains_key(module),
                    "duplicate scales for {module}"
                );
            }
            if let Some(parent) = name
                .strip_suffix(".gate_proj")
                .or_else(|| name.strip_suffix(".up_proj"))
            {
                ensure!(
                    !listed.contains_key(&format!("{parent}.gate_up_proj")),
                    "ambiguous oQh gate/up {key}"
                );
            }
            if let Some((parent, _)) = key.split_once(".mlp.experts.") {
                ensure!(
                    !listed.contains_key(&format!("{parent}.mlp.switch_mlp.down_proj")),
                    "ambiguous routed experts {key}"
                );
            }
        }
        for (name, code) in listed {
            let p = Projection::parse(self, &name, code)
                .with_context(|| format!("oQh projection {name}"))?;
            self.trellis.insert(name, p);
        }
        Ok(())
    }
}

impl Projection {
    fn parse(c: &Checkpoint, name: &str, code: u32) -> Result<Self> {
        let get = |field: &str| c.entry(&format!("{name}.tq_{field}"));
        let (words, scales, input, output) =
            (get("words")?, get("rscale")?, get("isign")?, get("osign")?);
        let routed = name.contains(".mlp.switch_mlp.");
        let shared = routed && name.ends_with(".gate_up_proj");
        ensure!(
            words.dtype == Dtype::U32
                && input.dtype == Dtype::U32
                && output.dtype == Dtype::U32
                && scales.dtype == Dtype::F32
                && words.shape.len() == 2 + usize::from(routed)
                && input.shape.len() == 2 + usize::from(routed && !shared),
            "invalid dtype or rank"
        );
        let rows = words.shape[1];
        let experts = words.shape.get(2).copied().unwrap_or(1);
        let signs = input.shape[0];
        ensure!(
            signs.is_power_of_two()
                && (2..=128).contains(&signs)
                && experts > 0
                && rows > 0
                && rows % 128 == 0
                && rows <= u32::MAX as usize
                && experts <= u32::MAX as usize,
            "invalid oQh block geometry"
        );
        let rotation = 32 * signs;
        let columns = input.shape[1]
            .checked_mul(rotation)
            .filter(|&n| n > 0 && n <= u32::MAX as usize)
            .context("invalid oQh width")?;
        let matches = |shape: &[usize], base: &[usize]| {
            shape.starts_with(base)
                && if routed {
                    shape[base.len()..] == [experts]
                } else {
                    shape.len() == base.len()
                }
        };
        ensure!(
            rotation == (1usize << columns.trailing_zeros()).min(4096)
                && (shared || input.shape.get(2).copied().unwrap_or(1) == experts)
                && words.shape[0].checked_mul(256) == Some(columns * code as usize)
                && matches(&scales.shape, &[rows])
                && matches(&output.shape, &[4, rows / 128]),
            "inconsistent oQh shape"
        );
        Ok(Self {
            code,
            columns,
            rows,
            experts,
            words,
            input,
            output,
            scales,
        })
    }
    pub fn project<'a>(
        &self,
        c: &'a Checkpoint,
        mut at: usize,
        mut n: usize,
    ) -> Result<Vec<Planes<'a>>> {
        let mut parts = vec![];
        let data = |e: &Entry| &c.files[e.file][e.bytes.clone()];
        let w = self.columns * self.code as usize / 64;
        let signs = self.columns / 8;
        ensure!(
            at % 128 == 0 && n % 128 == 0 && at + n <= self.rows * self.experts,
            "oQh projection requires whole output blocks"
        );
        while n > 0 {
            let expert = at / self.rows;
            let step = n.min(self.rows - at % self.rows);
            let start = if data(&self.input).len() == signs {
                0
            } else {
                expert * signs
            };
            parts.push(Planes {
                words: &data(&self.words)[at * w..(at + step) * w],
                input: &data(&self.input)[start..start + signs],
                output: &data(&self.output)[at / 8..(at + step) / 8],
                scales: &data(&self.scales)[at * 4..(at + step) * 4],
            });
            at += step;
            n -= step;
        }
        Ok(parts)
    }
}

pub(crate) struct Planes<'a> {
    pub words: &'a [u8],
    pub input: &'a [u8],
    pub output: &'a [u8],
    pub scales: &'a [u8],
}

/// Unstripe groups of four neighbouring 16x16 tiles, with all coarse
/// words preceding the refinement words. Never cross a 16-row boundary.
pub(crate) fn reorder(src: &[u8], dst: &mut [u8], columns: usize, code: usize) {
    let width = columns / 16;
    let row_bytes = width * code * 4;
    let coarse = match code {
        16 | 20 | 24 => code / 4,
        28 => 3,
        _ => 4,
    };
    let group = code / 4;
    let fine = group - coarse;
    for (row, out) in src
        .chunks_exact(row_bytes)
        .zip(dst.chunks_exact_mut(row_bytes))
    {
        for (stripe, placed) in row.chunks(32 * code * 4).zip(out.chunks_mut(32 * code * 4)) {
            let count = stripe.len() / (code * 4);
            for tile in (0..count).step_by(4) {
                for part in 0..4 {
                    for i in 0..group {
                        let word = if i < 4 {
                            4 * part + i
                        } else {
                            16 + (group - 4) * part + i - 4
                        };
                        let target = if i < fine {
                            4 * coarse + part * fine + i
                        } else {
                            part * coarse + i - fine
                        };
                        let dest = (tile * code + target * 4) * 4;
                        let offset = (word / 4 * 4 * count + tile * 4 + word % 4) * 4;
                        for j in 0..4 {
                            let at = offset + j * 16;
                            placed[dest + 4 * j..dest + 4 * j + 4]
                                .copy_from_slice(&stripe[at..at + 4]);
                        }
                    }
                }
            }
        }
    }
}
