// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, model/ModelDescriptor and family layouts.
//! CPU-only inspection. The same dimensions drive validation, allocation
//! and dispatch. Configuration fields never feed unchecked GPU dimensions.
use crate::{Capabilities, Info};
use anyhow::{bail, ensure, Context, Result};
use bq_core::Family::{self, *};
use serde_json::{json, Value};
use std::{fs, path::Path};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub family: Family,
    pub hidden: usize,
    pub layers: usize,
    pub vocab: usize,
    pub query: usize,
    pub kv: usize,
    pub dim: usize,
    pub experts: usize,
    pub top_k: usize,
    pub inner: usize,
    pub native: u32,
    pub maximum: u32,
}

impl Layout {
    pub fn for_family(family: Family) -> Self {
        let (hidden, layers, vocab, query, kv, dim, experts, top_k, inner) = match family {
            Qwen38 => (5120, 64, 248320, 24, 4, 256, 0, 0, 17408),
            Qwen36Moe => (2048, 40, 248320, 16, 2, 256, 256, 8, 512),
            Qwen35Moe => (3072, 48, 248320, 32, 2, 256, 256, 8, 1024),
            FlashNext => (2560, 48, 248320, 24, 2, 256, 512, 10, 640),
            Qwen4 => (2048, 40, 248320, 16, 2, 256, 256, 8, 512),
            Flint => (2048, 49, 150144, 32, 4, 128, 256, 6, 512),
            Inkling => (2304, 48, 201024, 24, 8, 128, 128, 8, 1152),
            Muse => (6656, 52, 202048, 32, 2, 128, 0, 0, 19968),
            Nemo => (3072, 40, 262144, 16, 1, 256, 512, 10, 4096),
        };
        let (native, maximum) = match family {
            Qwen4 | Muse | Nemo => (1_048_576, 1_048_576),
            Flint => (262_144, 262_144),
            Inkling => (1_010_000, 1_010_000),
            _ => (262_144, 1_010_000),
        };
        Self {
            family,
            hidden,
            layers,
            vocab,
            query,
            kv,
            dim,
            experts,
            top_k,
            inner,
            native,
            maximum,
        }
    }
    pub fn tokens(self) -> usize {
        if self.family == Inkling {
            200058
        } else {
            self.vocab
        }
    }
    pub fn weight_layers(self) -> usize {
        if self.family == Inkling {
            24
        } else {
            self.layers
        }
    }
    pub fn stops(self) -> &'static [u32] {
        match self.family {
            Inkling => &[200006],
            Flint => &[150001, 150003, 150005, 150018],
            Muse => &[200001, 200008],
            Nemo => &[2],
            _ => &[248044, 248046],
        }
    }
    fn mask(self) -> std::ops::RangeInclusive<usize> {
        let id = match self.family {
            Qwen38 => 248070,
            Flint => return 150019..=150143,
            Inkling => 200056,
            Muse => 201818,
            Nemo => 999,
            _ => 248077,
        };
        id..=id
    }
    pub fn hyper(self) -> bool {
        matches!(self.family, Qwen4 | FlashNext)
    }
    pub fn gdn_heads(self) -> usize {
        match self.family {
            Qwen4 | Qwen36Moe => 32,
            Qwen38 | FlashNext => 48,
            Qwen35Moe => 64,
            _ => 0,
        }
    }
    pub fn patch(self) -> u32 {
        match self.family {
            Inkling => 20,
            Muse | Nemo => 14,
            _ => 16,
        }
    }
    pub fn lora(self) -> bool {
        !matches!(self.family, Inkling | Nemo)
    }
    fn capabilities(self) -> Capabilities {
        let mut kv_formats = vec!["int8".into(), "bf16".into()];
        match self.family {
            Qwen4 => kv_formats.push("nvfp4".into()),
            Muse => kv_formats.push("q4_gs32_zpf16".into()),
            _ => {}
        }
        Capabilities {
            name: self.family.name().into(),
            native_context: self.native,
            maximum_context: self.maximum,
            vocabulary: self.tokens() as u32,
            hidden: self.hidden as u32,
            layers: self.layers as u32,
            experts: self.experts > 0,
            streamed_table: self.hyper(),
            sparse_kv: self.hyper(),
            recurrent: self.family.is_qwen() || self.family == Nemo,
            lora: self.lora(),
            kv_formats,
        }
    }
}

pub fn capabilities() -> Result<Vec<Capabilities>> {
    Ok(Family::ALL
        .into_iter()
        .map(|f| Layout::for_family(f).capabilities())
        .collect())
}

pub(crate) fn read(path: &Path) -> Result<Value> {
    let meta = fs::metadata(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        meta.is_file() && meta.len() <= 32 << 20,
        "invalid metadata file {}",
        path.display()
    );
    let v: Value = serde_json::from_slice(&fs::read(path)?)?;
    ensure!(v.is_object(), "expected JSON object in {}", path.display());
    Ok(v)
}

fn whole(v: &Value, name: &str) -> Result<usize> {
    let n = v[name]
        .as_u64()
        .with_context(|| format!("missing or invalid {name}"))?;
    Ok(u32::try_from(n).with_context(|| format!("{name} out of range"))? as usize)
}
fn sizes(v: &Value, fields: &[(&str, usize)]) -> Result<()> {
    for &(key, expected) in fields {
        let n = whole(v, key)?;
        ensure!(n == expected, "{key}: expected {expected}, found {n}");
    }
    Ok(())
}
fn stated(v: &Value, key: &str, expected: Value) -> Result<()> {
    ensure!(
        v[key].is_null() || v[key] == expected,
        "unsupported {key}: {}",
        v[key]
    );
    Ok(())
}

fn family(config: &Value, target: &str) -> Result<Layout> {
    let root = config["model_type"]
        .as_str()
        .context("missing model type")?;
    let mut text = config.clone();
    let kind;
    if root == "flint" {
        kind = root.to_owned();
    } else {
        let nested = config["text_config"]
            .as_object()
            .context("missing text_config")?;
        kind = nested
            .get("model_type")
            .and_then(Value::as_str)
            .map_or_else(|| format!("{root}_text"), str::to_owned);
        text.as_object_mut().unwrap().extend(nested.clone());
    }
    let t = &text;
    let mut shape = Layout::for_family(match (kind.as_str(), whole(t, "hidden_size")?) {
        ("qwen3_5_text", _) => Qwen38,
        ("qwen3_5_moe_text", 2048) => Qwen36Moe,
        ("qwen3_5_moe_text", 3072) => Qwen35Moe,
        ("qwen4_exp_text" | "qwen4_moe_text", 2048) => Qwen4,
        ("qwen4_exp_text" | "qwen4_moe_text", 2560) => FlashNext,
        ("inkling2_loop_text", _) => Inkling,
        ("flint", _) => Flint,
        ("muse_glimmer_text", _) => Muse,
        ("mistral_large5", _) => Nemo,
        _ => bail!("unrecognized model type or hidden size: {kind}"),
    });
    sizes(
        t,
        &[
            ("hidden_size", shape.hidden),
            ("num_hidden_layers", shape.weight_layers()),
            ("vocab_size", shape.vocab),
            ("num_attention_heads", shape.query),
            ("num_key_value_heads", shape.kv),
            ("head_dim", shape.dim),
        ],
    )?;
    if shape.family == Inkling {
        sizes(
            t,
            &[
                ("model_max_length", 1048576),
                ("unpadded_vocab_size", shape.tokens()),
                ("sliding_window_size", 1024),
                ("d_rel", 16),
                ("rel_extent", 1024),
                ("sconv_kernel_size", 4),
                ("n_layers_per_attn_res_block", 6),
                ("intermediate_size", 1152),
                ("n_routed_experts", 128),
                ("num_experts_per_tok", 8),
            ],
        )?;
        sizes(
            &t["loop_config"],
            &[
                ("core_start", 6),
                ("core_end", 18),
                ("num_passes", 3),
                ("gate_rank", 64),
            ],
        )?;
        ensure!(
            t["loop_config"]["is_varloop"] == false
                && t["local_layer_ids"]
                    == json!((0..24).filter(|i| i % 6 != 5).collect::<Vec<_>>())
                && t["rms_norm_eps"].as_f64() == Some(1e-6)
                && t["final_logit_softcapping"].as_f64() == Some(30.),
            "unsupported Inkling schedule or normalization"
        );
    } else {
        sizes(t, &[("max_position_embeddings", shape.native as usize)])?;
    }
    if target == "gguf" {
        if shape.experts > 0 && !t["num_experts"].is_null() {
            let experts = whole(t, "num_experts")?;
            ensure!(
                experts.is_multiple_of(8) && (shape.top_k..=shape.experts).contains(&experts),
                "invalid number of routed experts"
            );
            shape.experts = experts;
        }
    } else {
        ensure!(target == "mlx-affine", "unknown target format {target}");
        if shape.family.is_qwen() {
            validate_qwen(t, shape)?;
        }
        crate::weights::oqh::manifest(config, shape)?;
        quantization(config)?;
    }
    Ok(shape)
}

fn validate_qwen(t: &Value, s: Layout) -> Result<()> {
    sizes(
        t,
        &[
            ("linear_num_key_heads", 16),
            ("linear_num_value_heads", s.gdn_heads()),
            ("linear_key_head_dim", 128),
            ("linear_value_head_dim", 128),
            ("linear_conv_kernel_dim", 4),
            ("full_attention_interval", 4),
        ],
    )?;
    if s.experts > 0 {
        sizes(
            t,
            &[
                ("num_experts", s.experts),
                ("num_experts_per_tok", s.top_k),
                ("moe_intermediate_size", s.inner),
                ("shared_expert_intermediate_size", s.inner),
            ],
        )?;
    } else {
        sizes(t, &[("intermediate_size", s.inner)])?;
    }
    let r = &t["rope_parameters"];
    ensure!(
        t["rms_norm_eps"].as_f64() == Some(1e-6)
            && t["attention_bias"] == false
            && t["tie_word_embeddings"] == false
            && t["hidden_act"] == "silu"
            && r["rope_theta"].as_f64() == Some(1e7)
            && r["partial_rotary_factor"].as_f64() == Some(0.25)
            && r.get("rope_type").unwrap_or(&r["type"]) == "default",
        "unsupported Qwen normalization, gates or RoPE"
    );
    let layers = t["layer_types"].as_array().context("missing layer types")?;
    ensure!(
        layers.len() == s.layers
            && layers.iter().enumerate().all(|(i, l)| l
                == if i % 4 == 3 {
                    "full_attention"
                } else {
                    "linear_attention"
                }),
        "invalid attention schedule"
    );
    if s.hyper() {
        sizes(
            t,
            &[
                ("hc_count", 4),
                ("hc_lowrank", s.hidden / 8),
                ("indexer_n_heads", 4),
                ("indexer_head_dim", 128),
                ("indexer_kv_heads", 1),
                ("indexer_compress_ratio", 4),
                ("indexer_budget", 2048),
                ("ngram_size", 3),
                ("heads_per_ngram", 8),
                ("ple_conv_kernel_size", 4),
                ("ple_embed_dim", s.hidden),
                ("eos_token_id", 248044),
            ],
        )?;
        ensure!(t["ple_layer_ids"] == json!([2]), "invalid PLE layer");
        stated(t, "seed", json!(1234))?;
    } else {
        ensure!(t["attn_output_gate"] == true, "missing attention gate");
    }
    Ok(())
}

fn quantization(config: &Value) -> Result<()> {
    let mlx = &config["quantization"];
    if let Some(m) = mlx.as_object() {
        for q in std::iter::once(mlx).chain(m.values().filter(|v| v.is_object())) {
            let mode = q["mode"].as_str().unwrap_or("affine");
            let group = q["group_size"].as_u64().unwrap_or(64);
            let bits = q["bits"].as_u64().unwrap_or(4);
            ensure!(
                match mode {
                    "affine" => matches!(bits, 2..=6 | 8) && matches!(group, 32 | 64 | 128),
                    "mxfp4" | "mxfp8" | "nvfp4" => true,
                    _ => false,
                },
                "unsupported MLX weight format {mode}/{bits}/{group}"
            );
        }
    } else if !config["quantization_config"].is_null() {
        let q = &config["quantization_config"];
        match q["quant_method"].as_str() {
            Some("fp8") => ensure!(
                q["weight_block_size"] == json!([128, 128]) && q["fmt"] == "e4m3",
                "unsupported FP8 layout"
            ),
            Some(
                "modelopt" | "gptq" | "compressed-tensors" | "awq" | "auto-round" | "fractional_q4",
            ) => {}
            _ => bail!("invalid or unsupported quantization_config"),
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(crate) struct DraftLayout {
    pub layers: usize,
    pub inner: usize,
    pub query: usize,
    pub kv: usize,
    pub theta: f32,
    pub causal: bool,
    pub taps: Vec<usize>,
    pub mask: usize,
    pub block: usize,
    pub epsilon: f32,
}
impl DraftLayout {
    fn parse(d: &Value, s: Layout) -> Result<Self> {
        ensure!(
            d["architectures"] == json!(["DFlash2DraftModel"])
                && d["attention_bias"] == false
                && d["tie_word_embeddings"] == false
                && d["hidden_act"] == "silu",
            "incompatible DFlash2 architecture"
        );
        sizes(
            d,
            &[
                ("hidden_size", s.hidden),
                ("vocab_size", s.vocab),
                ("head_dim", 128),
                ("sliding_window", 2048),
            ],
        )?;
        let epsilon = d["rms_norm_eps"]
            .as_f64()
            .context("missing draft epsilon")? as f32;
        ensure!(
            epsilon == 1e-6 || (matches!(s.family, Muse | Nemo) && epsilon == 1e-5),
            "unsupported draft epsilon"
        );
        let f = &d["dflash_config"];
        sizes(
            f,
            &[
                ("conv_group_size", 16),
                ("conv_kernel_size", 2),
                ("selector_rank", 256),
            ],
        )?;
        let mask = whole(f, "mask_token_id")?;
        let block = whole(f, "block_size")?;
        ensure!(
            s.mask().contains(&mask) && block >= 8 && whole(f, "selector_top_k")? >= 16,
            "invalid draft mask, block size or selector"
        );
        let query = whole(d, "num_attention_heads")?;
        let kv = whole(d, "num_key_value_heads")?;
        let layers = whole(d, "num_hidden_layers")?;
        let inner = whole(d, "intermediate_size")?;
        let causal = d["is_causal"].as_bool().context("missing is_causal")?;
        let rope = &d["rope_parameters"];
        let theta = rope["rope_theta"]
            .as_f64()
            .context("missing draft RoPE base")? as f32;
        ensure!(
            matches!((query, kv), (16, 2) | (32, 8))
                && (1..=64).contains(&layers)
                && (64..=65536).contains(&inner)
                && inner.is_multiple_of(64)
                && theta.is_finite()
                && theta > 0.
                && rope["rope_type"] == "default"
                && d["layer_types"] == json!(vec!["sliding_attention"; layers]),
            "invalid DFlash2 shape or RoPE"
        );
        for obj in [d, f] {
            stated(
                obj,
                "num_target_layers",
                json!(if s.family == Nemo { 72 } else { s.layers }),
            )?;
            stated(obj, "attention_sink_bias", json!(false))?;
        }
        for (key, expected) in [
            ("has_embed_tokens", false),
            ("use_gemma_norm", false),
            ("rope_is_neox_style", true),
            ("is_neox_style", true),
        ] {
            stated(d, key, json!(expected))?;
        }
        stated(d, "draft_vocab_size", json!(s.vocab))?;
        stated(f, "valid_vocab_size", json!(s.tokens()))?;
        stated(f, "attention_mode", json!("gqa"))?;
        stated(
            f,
            "target_hidden_reduction",
            json!(match s.family {
                Qwen4 => "next_layer_mix",
                FlashNext => "stream_mean",
                _ => "none",
            }),
        )?;
        ensure!(
            f["attention_value_scale"].is_null() && f["projector_type"].is_null(),
            "unsupported draft projection"
        );
        if s.family == Inkling {
            ensure!(
                f["selector_softcap_mode"] == "after_correction"
                    && f["final_logit_softcapping"].as_f64() == Some(30.),
                "invalid Inkling selector"
            );
        }
        let count = match s.family {
            Qwen4 => s.layers - 1,
            Inkling | Nemo => s.layers + 1,
            _ => s.layers,
        };
        let mut taps = Vec::new();
        for raw in f["target_layer_ids"]
            .as_array()
            .context("missing capture layers")?
        {
            let mut i = usize::try_from(raw.as_u64().context("invalid capture layer")?)?;
            if s.family == Nemo {
                i = (0..=s.layers)
                    .find(|&l| l + (0xf7_7bde_f7bbu64 & ((1 << l) - 1)).count_ones() as usize == i)
                    .context("draft tap is not a mixer")?;
            }
            ensure!(
                i < count && taps.last().is_none_or(|&prev| prev < i),
                "invalid draft tap {i}"
            );
            taps.push(i);
        }
        ensure!((1..=8).contains(&taps.len()), "invalid draft tap count");
        stated(
            f,
            "capture_final_norm",
            json!(taps.last() == Some(&s.layers)),
        )?;
        Ok(Self {
            layers,
            inner,
            query,
            kv,
            theta,
            causal,
            taps,
            mask,
            block: block.min(16),
            epsilon,
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LoopPlan {
    pub first: usize,
    pub end: usize,
    pub passes: usize,
    pub mixers: Vec<usize>,
}
impl LoopPlan {
    fn parse(m: &Value, s: Layout) -> Result<Self> {
        ensure!(
            s.hyper() && m["format"] == "mlx_serve_looped_qwen4_exp_v1",
            "incompatible Qwen4 loop adapter"
        );
        sizes(
            m,
            &[
                ("hc_count", 4),
                ("hidden_size", s.hidden),
                ("coda_lora_layers", 0),
                ("loop_cd_omega", 0),
            ],
        )?;
        let first = whole(m, "core_start")?;
        let end = whole(m, "core_end")?;
        let passes = whole(m, "num_passes")?;
        ensure!(
            first > 1
                && first < end
                && end <= s.layers
                && (end - first) % 4 == 0
                && passes >= 2
                && m["mixer_source"] == "core_exit"
                && m["s_hat_mode"] == "rms_match"
                && m["delta_rms_match"] == true,
            "invalid Qwen4 loop range or mixing rule"
        );
        for key in ["sushi_compat", "has_dflash_bridges"] {
            stated(m, key, json!(false))?;
        }
        let mut mixers = Vec::new();
        for item in m["mixer_layers"]
            .as_array()
            .context("missing loop mixer layers")?
        {
            let layer = usize::try_from(item.as_u64().context("invalid loop layer")?)?;
            ensure!(
                (first..end).contains(&layer),
                "loop mixer outside the repeated blocks"
            );
            mixers.push(layer);
        }
        mixers.sort_unstable();
        mixers.dedup();
        let plan = Self {
            first,
            end,
            passes,
            mixers,
        };
        let layers = plan.last(s.layers);
        ensure!(
            layers <= u32::MAX as usize
                && (layers / 4) * 32 * s.kv * s.dim * 4 <= u32::MAX as usize,
            "loop layer offsets exceed the Metal address format"
        );
        Ok(plan)
    }
    pub fn last(&self, i: usize) -> usize {
        if i < self.first {
            i
        } else {
            i + (self.passes - 1) * (self.end - self.first)
        }
    }
    pub fn physical(&self, i: usize) -> (usize, usize) {
        let len = self.end - self.first;
        if i < self.first {
            (i, 0)
        } else if i >= self.last(self.end) {
            (i - (self.passes - 1) * len, 0)
        } else {
            (self.first + (i - self.first) % len, (i - self.first) / len)
        }
    }
}

#[derive(Debug)]
pub(crate) struct Descriptor {
    pub repeat: Option<LoopPlan>,
    pub shape: Layout,
    pub draft: DraftLayout,
    pub info: Info,
    pub target: String,
    pub vision: String,
    pub trellis: bool,
}

fn vision_config(v: &Value, s: Layout, source: &str) -> Result<()> {
    if source == "none" {
        return Ok(());
    }
    ensure!(
        matches!(source, "gguf" | "safetensors") && s.family.images(),
        "incompatible vision source"
    );
    let t = &v["vision_config"];
    match s.family {
        Inkling => {
            sizes(
                t,
                &[
                    ("num_hidden_layers", 23),
                    ("hidden_size", 1024),
                    ("num_attention_heads", 16),
                    ("projection_hidden_dim", 4096),
                    ("posemb_grid_size", 32),
                ],
            )?;
            ensure!(
                t.get("native_patch_size").unwrap_or(&t["patch_size"]) == 20
                    && t.get("adapter_merge_size")
                        .unwrap_or(&t["spatial_merge_size"])
                        == 2
                    && t["projector_bias"] == false,
                "invalid Inkling projector"
            );
        }
        Muse => sizes(
            t,
            &[
                ("num_hidden_layers", 50),
                ("hidden_size", 1536),
                ("num_attention_heads", 16),
                ("patch_size", 14),
            ],
        )?,
        Nemo => sizes(
            t,
            &[
                ("num_hidden_layers", 30),
                ("hidden_size", 2048),
                ("num_attention_heads", 16),
                ("patch_size", 14),
            ],
        )?,
        _ => {
            sizes(
                t,
                &[
                    ("depth", 27),
                    ("hidden_size", 1152),
                    ("num_heads", 16),
                    ("intermediate_size", 4304),
                    ("out_hidden_size", s.hidden),
                    ("patch_size", 16),
                    ("spatial_merge_size", 2),
                    ("temporal_patch_size", 2),
                    ("in_channels", 3),
                    ("num_position_embeddings", 2304),
                ],
            )?;
            ensure!(
                t["hidden_act"] == "gelu_pytorch_tanh"
                    && t["deepstack_visual_indexes"] == json!([]),
                "unsupported Qwen vision config"
            );
        }
    }
    Ok(())
}

pub fn recognize(target: &str, vision: &str, config: &str, draft: &str) -> Result<String> {
    let config = read(Path::new(config))?;
    let s = family(&config, target)?;
    vision_config(&config, s, vision)?;
    if !draft.is_empty() {
        DraftLayout::parse(&read(Path::new(draft))?, s)?;
    }
    Ok(s.family.name().into())
}

impl Descriptor {
    pub fn load(root: &Path, adapter: &str, context: u32) -> Result<Self> {
        let record = read(&root.join("model.json"))?;
        ensure!(record["version"] == 1, "invalid model assembly version");
        let target = record["target_format"]
            .as_str()
            .context("missing target format")?;
        let vision = record["vision_format"]
            .as_str()
            .context("missing vision format")?;
        let config = read(&root.join("config.json"))?;
        let shape = family(&config, target)?;
        let name = record["model"].as_str().context("missing model name")?;
        ensure!(
            name == shape.family.name(),
            "model family does not match assembly"
        );
        ensure!(
            context <= shape.maximum,
            "{name} supports at most {} tokens",
            shape.maximum
        );
        let mut draft = DraftLayout::parse(&read(&root.join("draft/config.json"))?, shape)?;
        vision_config(&config, shape, vision)?;
        if root.join("lora").is_dir() {
            ensure!(
                shape.lora() && config["omlx_oqh"].is_null(),
                "incompatible LoRA adapter"
            );
            let a = read(&root.join("lora/adapter_config.json"))?;
            #[cfg(target_os = "macos")]
            crate::weights::adapter::validate(&a)?;
            ensure!(
                (1..=256).contains(&whole(&a, "r")?)
                    && a["lora_alpha"].as_f64().is_some_and(|v| v > 0.),
                "invalid LoRA rank or alpha"
            );
        }
        let repeat = if adapter.is_empty() {
            None
        } else {
            let dir = Path::new(adapter);
            ensure!(
                dir.join("loop_adapter_mlx.safetensors").is_file(),
                "missing loop adapter weights"
            );
            let plan = LoopPlan::parse(&read(&dir.join("loop_adapter_mlx.json"))?, shape)?;
            for layer in &mut draft.taps {
                *layer = plan.last(*layer);
            }
            Some(plan)
        };
        let info = Info {
            name: name.into(),
            family: shape.family.name().into(),
            context: shape.native.max(context),
            vocabulary: shape.tokens() as u32,
            stops: shape.stops().to_vec(),
            vision: vision != "none",
            patch_size: shape.patch(),
            row_breaks: shape.family == Nemo,
            video_pool: if shape.family == Muse { 2 } else { 0 },
        };
        Ok(Self {
            shape,
            draft,
            repeat,
            info,
            trellis: target != "gguf" && !config["omlx_oqh"].is_null(),
            target: target.into(),
            vision: vision.into(),
        })
    }
}

pub fn inspect(root: &str, adapter: &str, context: u32) -> Result<Info> {
    Ok(Descriptor::load(Path::new(root), adapter, context)?.info)
}

pub fn check_files(dir: &str, target: &str, vision: &str, with_draft: bool) -> Result<()> {
    use crate::weights::{self, Source};
    let root = Path::new(dir);
    let config = read(&root.join("config.json"))?;
    let s = family(&config, target)?;
    vision_config(&config, s, vision)?;
    let src = Source::target(root, target == "gguf", s)?;
    weights::target(&src, s)?;
    #[cfg(target_os = "macos")]
    crate::vision::check_weights(root, vision, s)?;
    if with_draft {
        let path = root.join("draft");
        let d = DraftLayout::parse(&read(&path.join("config.json"))?, s)?;
        weights::draft(&Source::open(&path, false)?, s, &d)?;
    }
    Ok(())
}
