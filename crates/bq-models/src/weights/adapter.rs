// SPDX-License-Identifier: Apache-2.0
// Based on Splash 1.9.3 LoraAdapter.
//! Validate PEFT module pairs against the actual physical projections.
//! An adapter of a shared block is attached once and used on every pass.
use super::{Model, Source, Weight};
use crate::{
    descriptor::{read, Layout},
    gpu::{Buf, Gpu},
};
use anyhow::{bail, ensure, Context, Result};
use bq_core::Family;
use half::bf16;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub(crate) struct Update {
    pub rank: usize,
    pub a: Buf,
    pub b: Buf,
}
#[derive(Default)]
pub(crate) struct Scratch {
    pub rank: usize,
    pub stride: usize,
    pub shared: bool,
}

pub(crate) fn validate(config: &Value) -> Result<()> {
    ensure!(
        config["peft_type"] == "LORA",
        "expected a PEFT LoRA adapter"
    );
    for k in [
        "use_dora",
        "bias",
        "lora_bias",
        "fan_in_fan_out",
        "modules_to_save",
        "use_qalora",
        "trainable_token_indices",
        "layer_replication",
        "alora_invocation_tokens",
        "target_parameters",
        "arrow_config",
        "use_bdlora",
        "megatron_config",
        "kasa_config",
    ] {
        let v = &config[k];
        ensure!(
            v.is_null()
                || v == false
                || v == "none"
                || v == 0
                || v.as_array().is_some_and(Vec::is_empty)
                || v.as_object().is_some_and(serde_json::Map::is_empty),
            "unsupported LoRA option {k}"
        );
    }
    ensure!(
        config["init_lora_weights"].is_null()
            || config["init_lora_weights"].is_boolean()
            || config["init_lora_weights"] == "gaussian",
        "unsupported LoRA initialization"
    );
    ensure!(
        config["r"].as_u64().is_some_and(|n| (1..=256).contains(&n))
            && config["lora_alpha"].as_f64().is_some_and(|a| a > 0.),
        "invalid LoRA rank or alpha"
    );
    for k in ["rank_pattern", "alpha_pattern"] {
        ensure!(
            config[k].is_null() || config[k].is_object(),
            "invalid LoRA {k}"
        );
        if let Some(map) = config[k].as_object() {
            for (name, v) in map {
                ensure!(
                    !name.is_empty()
                        && v.as_f64().is_some_and(
                            |n| n > 0. && (k != "rank_pattern" || n.fract() == 0. && n <= 256.)
                        ),
                    "invalid {k} entry {name}"
                );
            }
        }
    }
    Ok(())
}

fn value(config: &Value, stem: &str, key: &str, default: &str) -> Result<f64> {
    let mut chosen = None;
    if let Some(map) = config[key].as_object() {
        for (pattern, v) in map {
            let Some(path) = stem.len().checked_sub(pattern.len()) else {
                continue;
            };
            if path > 0 && stem.as_bytes()[path - 1] != b'.' {
                continue;
            }
            if !pattern
                .bytes()
                .zip(stem.as_bytes()[path..].iter().copied())
                .all(|(a, b)| a == b'.' || a == b)
            {
                continue;
            }
            let next = v.as_f64().context("invalid LoRA pattern")?;
            ensure!(
                chosen.is_none_or(|prev| prev == next),
                "ambiguous {key} for {stem}"
            );
            chosen = Some(next);
        }
    }
    chosen
        .or_else(|| config[default].as_f64())
        .context("missing LoRA parameter")
}

struct Module<'a> {
    a: &'a str,
    b: String,
    offset: usize,
    rows: usize,
    rank: usize,
    scale: f32,
    tiled: usize,
}

/// Rows in the stored projection, accounting for joined beta/alpha
/// matrices and Muse's query/gate pair.
fn target(s: Layout, module: &str) -> Result<(&'static str, usize, Option<usize>)> {
    let (key, offset, rows) = match module {
        "lm_head" => ("output.weight", 0, None),
        "self_attn.q_proj" if s.family == Family::Muse => ("attn_q.weight", 0, Some(4096)),
        "self_attn.gate_proj" if s.family == Family::Muse => ("attn_q.weight", 4096, Some(4096)),
        "self_attn.q_proj" => ("attn_q.weight", 0, None),
        "self_attn.k_proj" => ("attn_k.weight", 0, None),
        "self_attn.v_proj" => ("attn_v.weight", 0, None),
        "self_attn.o_proj" => ("attn_output.weight", 0, None),
        "mlp.gate_proj" => ("ffn_gate.weight", 0, None),
        "mlp.up_proj" => ("ffn_up.weight", 0, None),
        "mlp.down_proj" => ("ffn_down.weight", 0, None),
        "linear_attn.in_proj_qkv" => ("qkv", 0, None),
        "linear_attn.in_proj_z" => ("z", 0, None),
        "linear_attn.in_proj_b" => ("beta_alpha", 0, Some(s.gdn_heads())),
        "linear_attn.in_proj_a" => ("beta_alpha", s.gdn_heads(), Some(s.gdn_heads())),
        "linear_attn.out_proj" => ("ssm_out.weight", 0, None),
        "mlp.shared_expert.gate_proj" => ("ffn_gate_shexp.weight", 0, None),
        "mlp.shared_expert.up_proj" => ("ffn_up_shexp.weight", 0, None),
        "mlp.shared_expert.down_proj" => ("ffn_down_shexp.weight", 0, None),
        _ => bail!("unsupported LoRA module {module}"),
    };
    ensure!(
        s.family != Family::Flint || !key.contains("_shexp"),
        "cannot adapt a split shared expert"
    );
    Ok((key, offset, rows))
}

fn narrow(x: f32) -> Result<u16> {
    ensure!(x.is_finite(), "non-finite scaled LoRA weight");
    Ok(bf16::from_f32(x.clamp(bf16::MIN.to_f32(), bf16::MAX.to_f32())).to_bits())
}
fn update(
    gpu: &Gpu,
    src: &Source,
    weight: &Weight,
    parts: &[Module<'_>],
) -> Result<Option<Update>> {
    let rank = parts
        .iter()
        .map(|p| p.rank)
        .sum::<usize>()
        .next_multiple_of(32);
    let (k, n) = (weight.cols, weight.rows);
    let mut a = vec![0u16; rank * k];
    let mut b = vec![0u16; rank * n];
    let mut start = 0;
    let mut active = false;
    for part in parts {
        let left = src.tensor(part.a, &[k, part.rank])?.floats()?;
        let right = src.tensor(&part.b, &[part.rank, part.rows])?.floats()?;
        ensure!(
            part.offset + part.rows <= n && n % 32 == 0,
            "adapter rows outside projection"
        );
        let peak = right
            .iter()
            .map(|v| (f64::from(*v) * f64::from(part.scale)).abs())
            .fold(0f64, f64::max);
        if peak > 0. && left.iter().any(|&v| v != 0.) {
            active = true;
            // Balance the two BF16 factors with an exact power of two.
            let multiplier = 2f64.powi((peak.log2().floor() as i32 + 1).clamp(-120, 120));
            for (i, x) in left.chunks_exact(k).enumerate() {
                let dest = &mut a[(start + i) * k..(start + i + 1) * k];
                for (j, &value) in x.iter().enumerate() {
                    let index = if part.tiled == 0 {
                        j
                    } else {
                        let h = j / 128;
                        let per = part.tiled / 16;
                        (h % per * 16 + h / per) * 128 + j % 128
                    };
                    dest[index] = narrow((f64::from(value) * multiplier) as f32)?;
                }
            }
            for (i, row) in right.chunks_exact(part.rank).enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    b[(i + part.offset) * rank + start + j] =
                        narrow((f64::from(value) * f64::from(part.scale) / multiplier) as f32)?;
                }
            }
        }
        start += part.rank;
    }
    if !active {
        return Ok(None);
    }
    Ok(Some(Update {
        rank,
        a: gpu.upload(&a)?,
        b: gpu.upload(&b)?,
    }))
}

pub(crate) fn attach(
    gpu: &Gpu,
    dir: &Path,
    s: Layout,
    tiled_heads: bool,
    model: &mut Model,
) -> Result<Scratch> {
    let mut scratch = Scratch::default();
    if !dir.is_dir() {
        return Ok(scratch);
    }
    let c = read(&dir.join("adapter_config.json"))?;
    validate(&c)?;
    let file = Source::adapter(&dir.join("adapter_model.safetensors"))?;
    let mut groups = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for key in file.names() {
        if let Some(b) = key.strip_suffix(".lora_B.weight") {
            ensure!(
                file.has(&format!("{b}.lora_A.weight")),
                "missing LoRA A for {b}"
            );
            continue;
        }
        let name = key
            .strip_suffix(".lora_A.weight")
            .with_context(|| format!("unsupported LoRA tensor {key}"))?;
        let stem = name.strip_prefix("base_model.model.").unwrap_or(name);
        let (index, module) = if stem == "lm_head" {
            (None, stem)
        } else {
            let path = stem
                .strip_prefix("model.language_model.")
                .or_else(|| stem.strip_prefix("model."))
                .unwrap_or(stem);
            let (id, key) = path
                .strip_prefix("layers.")
                .and_then(|s| s.split_once('.'))
                .context("invalid LoRA target")?;
            (Some(id.parse::<usize>()?), key)
        };
        ensure!(seen.insert((index, module)), "duplicate LoRA projection");
        let (dst, offset, rows) = target(s, module)?;
        let layer = if let Some(i) = index {
            model.layers.get(i).context("invalid LoRA layer")?
        } else {
            &model.head
        };
        let w = layer
            .get(dst)
            .with_context(|| format!("no projection {stem}"))?;
        let rank = value(&c, stem, "rank_pattern", "r")? as usize;
        let alpha = value(&c, stem, "alpha_pattern", "lora_alpha")?;
        let scale = (alpha
            / if c["use_rslora"] == true {
                (rank as f64).sqrt()
            } else {
                rank as f64
            }) as f32;
        ensure!(
            scale.is_finite() && scale > 0.,
            "invalid LoRA scale for {stem}"
        );
        let tiled = if tiled_heads && module == "linear_attn.out_proj" {
            s.gdn_heads()
        } else {
            0
        };
        let part = Module {
            a: key,
            b: format!("{name}.lora_B.weight"),
            rank,
            scale,
            offset,
            rows: rows.unwrap_or(w.rows),
            tiled,
        };
        groups
            .entry((index, dst))
            .or_insert_with(Vec::new)
            .push(part);
    }
    ensure!(!groups.is_empty(), "empty LoRA adapter");
    for ((index, key), mut parts) in groups {
        parts.sort_by_key(|p| p.offset);
        let layer = if let Some(i) = index {
            &mut model.layers[i]
        } else {
            &mut model.head
        };
        let w = layer.weights.get_mut(key).unwrap();
        if let Some(update) = update(gpu, &file, w, &parts)? {
            scratch.rank = scratch.rank.max(update.rank);
            scratch.shared |= key.contains("_shexp");
            if index.is_some() {
                scratch.stride = scratch
                    .stride
                    .max(w.rows)
                    .max(4096 + s.gdn_heads() * 256 + 256)
                    .max((s.query + s.kv) * s.dim * 2);
            }
            w.update = Some(Box::new(update));
        }
    }
    Ok(scratch)
}
