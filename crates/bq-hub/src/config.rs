// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, install/gguf.py. See THIRD_PARTY_NOTICES.md.
//! Convert only the GGUF fields needed by the shape-checked native descriptors.
//! The two Inkling encodings count the loop's layers differently.
use anyhow::{bail, ensure, Context, Result};
use bq_core::Family;
use bq_formats::Gguf;
use serde_json::{json, Value};

struct Header<'a, T> {
    file: &'a Gguf<T>,
    prefix: &'a str,
    layers: usize,
    total: usize,
}

impl<T: AsRef<[u8]>> Header<'_, T> {
    fn key(&self, key: &str) -> String {
        format!("{}.{}", self.prefix, key)
    }
    fn count(&self, key: &str) -> Result<usize> {
        Ok(self.file.integer(&self.key(key))?.try_into()?)
    }
    fn flag(&self, key: &str) -> Result<bool> {
        match self.count(key)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => bail!("invalid flag {key}"),
        }
    }
    fn real(&self, key: &str) -> Result<f64> {
        let n = self.file.real(&self.key(key))?;
        ensure!(n.is_finite(), "invalid number {key}");
        // Native descriptors check config.json decimals exactly. Preserve the
        // shortest round-trip FLOAT32 spelling (e.g. Inkling's 1e-6 epsilon).
        n.to_string().parse().context("invalid GGUF decimal")
    }
    fn array(&self, key: &str) -> Result<Vec<u64>> {
        let mut items = self.file.integers(&self.key(key))?;
        ensure!(
            items.len() == self.total || items.len() == self.layers,
            "invalid per-layer array {key}"
        );
        items.truncate(self.layers);
        Ok(items)
    }
    fn size(&self, key: &str, selected: Option<&[usize]>) -> Result<usize> {
        let n = if let Ok(n) = self.count(key) {
            n
        } else {
            let a = self.array(key)?;
            let mut found = None;
            for (i, &n) in a.iter().enumerate() {
                if selected.is_some_and(|s| !s.contains(&i)) {
                    continue;
                }
                ensure!(found.is_none_or(|v| v == n), "inconsistent {key}");
                found = Some(n);
            }
            found
                .with_context(|| format!("no layers for {key}"))?
                .try_into()?
        };
        ensure!(
            n > 0 && n <= u32::MAX as usize,
            "invalid {}.{key}",
            self.prefix
        );
        Ok(n)
    }
    fn sizes(&self, map: &mut Value, fields: &[(&str, &str)]) -> Result<()> {
        for (field, key) in fields {
            if map.get(*field).is_none() {
                map[*field] = self.size(key, None)?.into();
            }
        }
        Ok(())
    }
    fn reals(&self, map: &mut Value, fields: &[(&str, &str)]) -> Result<()> {
        for (field, key) in fields {
            map[*field] = self.real(key)?.into();
        }
        Ok(())
    }
    fn layers(&self) -> Result<Vec<&'static str>> {
        self.array("attention.sliding_window_pattern")?
            .into_iter()
            .map(|v| match v {
                0 => Ok("full_attention"),
                1 => Ok("sliding_attention"),
                _ => bail!("invalid sliding window pattern"),
            })
            .collect()
    }
    fn stops(&self) -> Result<Vec<u64>> {
        if self.file.has("tokenizer.ggml.eog_token_ids") {
            return self.file.integers("tokenizer.ggml.eog_token_ids");
        }
        let eos = self.file.integer("tokenizer.ggml.eos_token_id")?;
        if self.prefix == "flint" {
            let tokens = self.file.strings("tokenizer.ggml.tokens")?;
            let types = self.file.integers("tokenizer.ggml.token_type")?;
            let mut stops = vec![];
            for tag in [
                "<|end_of_text|>",
                "<|user|>",
                "<|observation|>",
                "<|developer|>",
            ] {
                let i = tokens
                    .iter()
                    .position(|&v| v == tag)
                    .context("missing Flint control token")?;
                ensure!(
                    types.get(i) == Some(&3),
                    "Flint stop tag is not a control token"
                );
                stops.push(i as u64);
            }
            ensure!(stops.contains(&eos), "invalid Flint EOS");
            Ok(stops)
        } else {
            Ok(vec![eos, self.file.integer("tokenizer.ggml.eot_token_id")?])
        }
    }
    fn gating(&self) -> Result<&'static str> {
        match self.count("expert_gating_func")? {
            1 => Ok("softmax"),
            2 => Ok("sigmoid"),
            n => bail!("unknown router {n}"),
        }
    }
    fn inkling(&self, vocab: usize) -> Result<Value> {
        let expanded = self.prefix == "inkling2";
        let (a, b, n) = if expanded {
            ("loop.core_start", "loop.core_end", "num_loops")
        } else {
            ("loop.start", "loop.end", "loop.count")
        };
        let (start, end, passes) = (self.count(a)?, self.count(b)?, self.size(n, None)?);
        ensure!(start < end && end <= self.layers, "invalid Inkling loop");
        let repeated = if expanded {
            (passes - 1)
                .checked_mul(end - start)
                .context("loop overflow")?
        } else {
            0
        };
        let layers = self
            .layers
            .checked_sub(repeated)
            .context("invalid repeated layers")?;
        ensure!(end <= layers, "missing loop layers");
        let pattern = self.layers()?;
        let index = |i: usize| if i >= end { i + repeated } else { i };
        let local = (0..layers)
            .filter(|&i| pattern[index(i)] == "sliding_attention")
            .collect::<Vec<_>>();
        let applications = local.iter().copied().map(index).collect::<Vec<_>>();
        let padded = self.size("vocab_size", None)?;
        ensure!(
            padded >= vocab && self.size("vocab_size_unpadded", None)? == vocab,
            "Inkling vocabulary mismatch"
        );
        let mut t = json!({
            "num_hidden_layers":layers,"vocab_size":padded,"unpadded_vocab_size":vocab,
            "local_layer_ids":local,"swa_num_attention_heads":self.size("attention.head_count",Some(&applications))?,
            "swa_num_key_value_heads":self.size("attention.head_count_kv",Some(&applications))?,
            "loop_config":{"core_start":start,"core_end":end,"num_passes":passes,"gate_rank":self.size("loop.gate_rank",None)?,
                "is_varloop":!expanded && self.flag("loop.varying")?},
            "eos_token_id":self.file.integer("tokenizer.ggml.eos_token_id")?
        });
        self.sizes(
            &mut t,
            &[
                ("model_max_length", "context_length"),
                ("d_rel", "attention.relative_length"),
                ("rel_extent", "attention.relative_extent"),
                ("log_scaling_n_floor", "attention.log_scale_floor"),
                ("sliding_window_size", "attention.sliding_window"),
                ("swa_head_dim", "attention.key_length_swa"),
                ("sconv_kernel_size", "shortconv.l_cache"),
                ("n_layers_per_attn_res_block", "attn_res.block_size"),
                ("n_routed_experts", "expert_count"),
                ("num_experts_per_tok", "expert_used_count"),
                ("intermediate_size", "expert_feed_forward_length"),
            ],
        )?;
        self.reals(
            &mut t,
            &[
                ("log_scaling_alpha", "attention.log_scale_alpha"),
                ("rms_norm_eps", "attention.layer_norm_rms_epsilon"),
                ("qk_l2_clip_threshold", "attention.qk_clip"),
                ("rel_l2_clip_threshold", "attention.relative_clip"),
                ("final_logit_softcapping", "final_logit_softcapping"),
                ("mlp_gate_softcap", "activation.situ_beta"),
                ("mlp_up_softcap", "activation.situ_linear_beta"),
                ("route_scale", "expert_weights_scale"),
            ],
        )?;
        Ok(t)
    }
    fn nemo(&self) -> Result<Value> {
        let mut pattern = String::new();
        let (a, b, c) = (
            "attention.head_count_kv",
            "feed_forward_length",
            "expert_feed_forward_length",
        );
        let masks = [self.array(a)?, self.array(b)?, self.array(c)?];
        let mut active = [vec![], vec![], vec![]];
        for i in 0..self.layers {
            ensure!(
                masks[1][i] == 0 || masks[2][i] == 0,
                "both dense and expert FFN in layer {i}"
            );
            for j in 0..3 {
                if masks[j][i] != 0 {
                    active[j].push(i);
                    pattern.push(['*', '-', 'E'][j]);
                } else if j == 0 {
                    pattern.push('M');
                }
            }
        }
        let heads = self.size("ssm.group_count", None)?;
        let inner = self.size("ssm.inner_size", None)?;
        ensure!(inner % heads == 0, "invalid linear heads");
        let mut t = json!({
            "num_key_value_heads":self.size(a,Some(&active[0]))?,"intermediate_size":self.size(b,Some(&active[1]))?,
            "moe_intermediate_size":self.size(c,Some(&active[2]))?,"hybrid_layer_pattern":pattern,
            "linear_num_key_heads":heads,"linear_value_head_dim":inner/heads,
            "router_bias_space":self.file.text(&self.key("router_bias_space"))?,"scoring_func":self.gating()?,
            "norm_topk_prob":self.flag("expert_weights_norm")?,"eos_token_id":self.file.integer("tokenizer.ggml.eos_token_id")?
        });
        self.sizes(
            &mut t,
            &[
                ("v_head_dim", "attention.value_length"),
                ("num_residual_streams", "hyper_connection.count"),
                ("linear_key_head_dim", "ssm.state_size"),
                ("linear_conv_kernel_dim", "ssm.conv_kernel"),
                ("n_routed_experts", "expert_count"),
                ("num_experts_per_tok", "expert_used_count"),
                ("moe_latent_size", "moe_latent_size"),
                ("n_shared_experts", "expert_shared_count"),
                ("index_topk", "attention.indexer.top_k"),
                ("index_n_heads", "attention.indexer.head_count"),
                ("index_head_dim", "attention.indexer.key_length"),
            ],
        )?;
        self.reals(
            &mut t,
            &[
                ("rms_norm_eps", "attention.layer_norm_rms_epsilon"),
                ("routed_scaling_factor", "expert_weights_scale"),
                ("indexer_norm_eps", "attention.layer_norm_epsilon"),
            ],
        )?;
        Ok(t)
    }
}

pub(crate) fn gguf<T: AsRef<[u8]>>(file: &Gguf<T>) -> Result<(Family, Value)> {
    let arch = file
        .architecture
        .as_deref()
        .context("GGUF has no architecture")?;
    let total: usize = file.integer(&format!("{arch}.block_count"))?.try_into()?;
    let mtp = format!("{arch}.nextn_predict_layers");
    let layers = total
        .checked_sub(if file.has(&mtp) {
            file.integer(&mtp)?.try_into()?
        } else {
            0
        })
        .context("bad MTP count")?;
    ensure!(layers > 0 && total <= 4096, "invalid layer count");
    let h = Header {
        file,
        prefix: arch,
        total,
        layers,
    };
    let vocab = file.strings("tokenizer.ggml.tokens")?.len();
    let (family, kind) = match (arch, layers, h.size("embedding_length", None)?) {
        ("qwen35", _, _) => (Family::Qwen38, "qwen3_5_text"),
        ("qwen35moe", 40, 2048) => (Family::Qwen36Moe, "qwen3_5_moe_text"),
        ("qwen35moe", 48, 3072) => (Family::Qwen35Moe, "qwen3_5_moe_text"),
        ("qwen4exp", 40, 2048) => (Family::Qwen4, "qwen4_exp_text"),
        ("qwen4exp", 48, 2560) => (Family::FlashNext, "qwen4_exp_text"),
        ("inkling2" | "inkling2_loop", _, _) => (Family::Inkling, "inkling2_loop_text"),
        ("flint", _, _) => (Family::Flint, "flint"),
        ("muse-glimmer", _, _) => (Family::Muse, "muse_glimmer_text"),
        ("nemochonk", _, _) => (Family::Nemo, "mistral_large5"),
        _ => bail!("unsupported GGUF model {arch} with {layers} layers"),
    };
    let mut t = match family {
        Family::Inkling => h.inkling(vocab)?,
        Family::Nemo => h.nemo()?,
        Family::Muse => {
            json!({"layer_types":h.layers()?,"output_multiplier":h.real("logit_scale")?,
            "final_logit_softcapping":h.real("final_logit_softcapping")?,"eos_token_id":h.stops()?,
            "rms_norm_eps":h.real("attention.layer_norm_rms_epsilon")?,"sliding_window":h.size("attention.sliding_window",None)?,
            "intermediate_size":h.size("feed_forward_length",None)?})
        }
        Family::Flint => {
            let dense = h.count("leading_dense_block_count")?;
            ensure!(dense < layers, "invalid dense layer count");
            let skip = h
                .array("attention.rope_pattern")?
                .iter()
                .enumerate()
                .filter_map(|(i, v)| (*v == 0).then_some(i))
                .collect::<Vec<_>>();
            json!({"mlp_only_layers":(0..dense).collect::<Vec<_>>(),"no_rope_layer_indices":skip,
                "layer_types":h.layers()?,"sliding_window":h.size("attention.sliding_window",None)?,"eos_token_id":h.stops()?,
                "router_score_function":h.gating()?,"norm_topk_prob":h.flag("expert_weights_norm")?,
                "num_experts_per_tok":h.size("expert_used_count",None)?,"intermediate_size":h.size("feed_forward_length",None)?,
                "moe_intermediate_size":h.size("expert_feed_forward_length",None)?,
                "shared_expert_intermediate_size":h.size("expert_shared_feed_forward_length",None)?})
        }
        _ => json!({}),
    };
    h.sizes(
        &mut t,
        &[
            ("hidden_size", "embedding_length"),
            ("max_position_embeddings", "context_length"),
            ("num_attention_heads", "attention.head_count"),
            ("num_key_value_heads", "attention.head_count_kv"),
            ("head_dim", "attention.key_length"),
        ],
    )?;
    if !matches!(family, Family::Muse | Family::Qwen38) {
        t["num_experts"] = h.size("expert_count", None)?.into();
    }
    t["model_type"] = kind.into();
    if t.get("num_hidden_layers").is_none() {
        t["num_hidden_layers"] = layers.into();
    }
    if t.get("vocab_size").is_none() {
        t["vocab_size"] = vocab.into();
    }
    Ok((
        family,
        if family == Family::Flint {
            t
        } else {
            json!({"model_type":kind.trim_end_matches("_text"),"text_config":t})
        },
    ))
}

pub(crate) fn projector(config: &mut Value, family: Family, file: &Gguf) -> Result<()> {
    ensure!(
        file.architecture.as_deref() == Some("clip"),
        "expected a CLIP projector"
    );
    let kind = file
        .text("clip.projector_type")
        .or_else(|_| file.text("clip.vision.projector_type"))?;
    let h = Header {
        file,
        prefix: "clip.vision",
        total: 0,
        layers: 0,
    };
    let n = |key: &str| h.size(key, None);
    let tensor = |key: &str| file.tensors().iter().find(|t| t.name == key);
    let matrix = |key: &str| -> Result<(usize, usize)> {
        let d = &tensor(key)
            .with_context(|| format!("projector tensor {key} missing"))?
            .dimensions;
        ensure!(d.len() == 2, "invalid projector shape");
        Ok((d[0], d[1]))
    };
    let (layers, hidden, heads, inner, patch, size) = (
        n("block_count")?,
        n("embedding_length")?,
        n("attention.head_count")?,
        n("feed_forward_length")?,
        n("patch_size")?,
        n("image_size")?,
    );
    ensure!(layers <= 4096 && size % patch == 0, "invalid vision grid");
    let side = size / patch;
    let eps = || h.real("attention.layer_norm_epsilon");
    let merge = || n("spatial_merge_size");
    let v = match (family, kind) {
        (Family::Inkling, "inkling2v") => {
            json!({"model_type":"inkling2_vision","num_hidden_layers":layers,"hidden_size":hidden,
            "num_attention_heads":heads,"text_hidden_size":n("projection_dim")?,"native_patch_size":patch,"adapter_merge_size":merge()?,
            "mlp_ratio":inner as f64/hidden as f64,"posemb_grid_size":side,"projection_hidden_dim":matrix("mm.1.weight")?.1,
            "projector_bias":tensor("mm.1.bias").is_some(),"layer_norm_eps":eps()?})
        }
        (Family::Muse, "muse-glimmer-1.5") => {
            let unit = merge()?;
            let s = side / unit;
            ensure!(
                s > 0
                    && side % unit == 0
                    && matrix("v.position_embd.weight")?.1 == s * s
                    && tensor("v.patch_embd.weight").is_some()
                    && tensor("v.patch_embd.weight.1").is_some(),
                "invalid temporal projector"
            );
            if file.has("clip.use_gelu") {
                ensure!(file.integer("clip.use_gelu")? == 1, "expected GELU");
            }
            let (out, proj) = matrix("mm.0.weight")?;
            config["out_hidden_size"] = out.into();
            config["projector_hidden_size"] = proj.into();
            config["projector_hidden_act"] = "gelu".into();
            let pattern = (1..=layers)
                .map(|i| {
                    if i % 4 == 0 || i == layers {
                        "full_attention"
                    } else {
                        "window_attention"
                    }
                })
                .collect::<Vec<_>>();
            json!({"model_type":"muse_glimmer_vision","num_hidden_layers":layers,"hidden_size":hidden,"num_attention_heads":heads,
                "intermediate_size":inner,"patch_size":patch,"merge_size":unit,"hidden_act":"gelu","layer_norm_eps":eps()?,
                "pos_emb_height":s,"pos_emb_width":s,"max_position_embeddings":s*s,"patch_temporal":2,"layer_types":pattern,
                "rope_parameters":{"rope_theta":10000.0,"rope_type":"default"},"use_ij_pos_encoding":true,"video_compression_ratio":4})
        }
        (Family::Nemo, "pixtral") => {
            ensure!(file.integer("clip.use_silu")? == 1, "expected SiLU");
            config["spatial_merge_size"] = merge()?.into();
            config["projector_gelu_tanh_approximate"] = true.into();
            config["add_pre_mm_projector_layer_norm"] =
                tensor("mm.input_norm.weight").is_some().into();
            config["adapter_bias"] = tensor("mm.1.bias").is_some().into();
            json!({"model_type":"pixtral","num_hidden_layers":layers,"hidden_size":hidden,"num_attention_heads":heads,
                "intermediate_size":inner,"patch_size":patch,"image_size":size,"hidden_act":"silu","rope_theta":10000.0,"rms_norm_eps":eps()?})
        }
        (f, "qwen3vl_merger") if f.is_qwen() => {
            ensure!(
                file.integer("clip.use_gelu")? == 1
                    && file
                        .integers("clip.vision.is_deepstack_layers")?
                        .iter()
                        .all(|&v| v == 0),
                "unsupported Qwen projector"
            );
            json!({"depth":layers,"hidden_size":hidden,"num_heads":heads,"intermediate_size":inner,
                "out_hidden_size":n("projection_dim")?,"patch_size":patch,"spatial_merge_size":merge()?,
                "temporal_patch_size":2,"in_channels":3,"num_position_embeddings":side*side,
                "hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]})
        }
        _ => bail!("projector {kind} is incompatible with {}", family.name()),
    };
    config["vision_config"] = v;
    Ok(())
}

#[test]
fn gguf_inkling_epsilon_matches_decimal_config() {
    let key = "inkling2_loop.attention.layer_norm_rms_epsilon";
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3_u32.to_le_bytes());
    bytes.extend(0_u64.to_le_bytes());
    bytes.extend(1_u64.to_le_bytes());
    bytes.extend((key.len() as u64).to_le_bytes());
    bytes.extend(key.as_bytes());
    bytes.extend(6_u32.to_le_bytes()); // GGUF_TYPE_FLOAT32
    bytes.extend(1e-6_f32.to_le_bytes());
    let file = Gguf::parse(&bytes).unwrap();
    let header = Header {
        file: &file,
        prefix: "inkling2_loop",
        layers: 0,
        total: 0,
    };
    let mut config = json!({});
    header
        .reals(
            &mut config,
            &[("rms_norm_eps", "attention.layer_norm_rms_epsilon")],
        )
        .unwrap();
    assert_eq!(config["rms_norm_eps"], json!(1e-6_f64));
}
