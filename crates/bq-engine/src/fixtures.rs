//! Metadata and byte-level fixtures only. No device, model graph or inference.
use super::*;
use crate::decode::Decoder;
use serde_json::{json, Value};
use std::{fs, path::Path};

fn tiny_file(path: &Path, key: &str) {
    let body = json!({key:{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}).to_string();
    let data = [
        (body.len() as u64).to_le_bytes().as_slice(),
        body.as_bytes(),
        &[0, 0],
    ]
    .concat();
    fs::write(path, data).unwrap();
}

fn synthetic_snapshot(root: &Path) {
    let layers = (0..40)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect::<Vec<_>>();
    let target = json!({
        "model_type":"qwen4_exp","quantization":{"mode":"affine","bits":4,"group_size":64},
        "text_config":{"model_type":"qwen4_exp_text","hidden_size":2048,"num_hidden_layers":40,
            "max_position_embeddings":1048576,"num_attention_heads":16,"num_key_value_heads":2,
            "head_dim":256,"vocab_size":248320,"num_experts":256,"linear_num_key_heads":16,"linear_num_value_heads":32,
            "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"full_attention_interval":4,
            "rms_norm_eps":1e-6,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
            "attention_bias":false,"tie_word_embeddings":false,"hidden_act":"silu","layer_types":layers,
            "rope_parameters":{"rope_type":"default","rope_theta":1e7,"partial_rotary_factor":0.25},
            "hc_count":4,"hc_lowrank":256,"indexer_n_heads":4,"indexer_head_dim":128,"indexer_kv_heads":1,
            "indexer_compress_ratio":4,"indexer_budget":2048,"ngram_size":3,"heads_per_ngram":8,
            "ple_conv_kernel_size":4,"ple_embed_dim":2048,"eos_token_id":248044,"ple_layer_ids":[2]
        }
    });
    fs::write(root.join("config.json"), target.to_string()).unwrap();
    tiny_file(&root.join("model.safetensors"), "fixture");
    let dir = root.join("draft");
    fs::create_dir(&dir).unwrap();
    let draft = json!({
        "architectures":["DFlash2DraftModel"],"num_hidden_layers":5,"hidden_size":2048,
        "intermediate_size":6144,"vocab_size":248320,"num_target_layers":40,"num_attention_heads":16,"num_key_value_heads":2,
        "head_dim":128,"sliding_window":2048,"rms_norm_eps":1e-6,"is_causal":true,"attention_bias":false,
        "tie_word_embeddings":false,"hidden_act":"silu","rope_parameters":{"rope_type":"default","rope_theta":1e7},
        "dflash_config":{"conv_group_size":16,"conv_kernel_size":2,"selector_rank":256,"mask_token_id":248077,
            "selector_top_k":16,"block_size":8,"target_hidden_reduction":"next_layer_mix",
            "target_layer_ids":[19,23,27,31,35]},"layer_types":vec!["sliding_attention";5]
    });
    fs::write(dir.join("config.json"), draft.to_string()).unwrap();
    tiny_file(&dir.join("model.safetensors"), "draft.fixture");
    let mut next = 256;
    let mut vocab = json!({});
    for b in 0..=255u32 {
        let c = if matches!(b,33..=126|161..=172|174..=255) {
            b
        } else {
            next += 1;
            next - 1
        };
        vocab[char::from_u32(c).unwrap().to_string()] = b.into();
    }
    let mut controls = vec![];
    for (id, s) in [
        (248044, "<|endoftext|>"),
        (248045, "<|im_start|>"),
        (248046, "<|im_end|>"),
        (248068, "<think>"),
        (248069, "</think>"),
    ] {
        vocab[s] = id.into();
        controls.push(json!({"id":id,"content":s,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}));
    }
    let tokenizer = json!({"version":"1.0","added_tokens":controls,
        "model":{"type":"BPE","vocab":vocab,"merges":[]},
        "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
        "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}});
    fs::write(root.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    fs::write(
        root.join("tokenizer_config.json"),
        r#"{"eos_token":"<|im_end|>"}"#,
    )
    .unwrap();
    fs::write(root.join("chat_template.jinja"),"{% for m in messages %}<|im_start|>{{m.role}} {{m.content}}<|im_end|>{% endfor %}<|im_start|>assistant{% if enable_thinking %}<think>{% endif %}").unwrap();
}

#[test]
fn synthetic_mlx_frontend_and_draft_metadata() {
    let tmp = tempfile::tempdir().unwrap();
    synthetic_snapshot(tmp.path());
    let model = Model::prepare(Config::new(tmp.path())).unwrap();
    assert_eq!(model.family(), Family::Qwen4);
    assert_eq!(model.max_context(), 1_048_576);
    assert!(!model.vision());
    // Metadata is sufficient to count tokens, but a scalar is no checkpoint.
    assert!(model.check_weights().is_err());
    let mut r = Request::chat(vec![Message::system("rules"), Message::user("杭州")]);
    r.reasoning_effort = Some(ReasoningEffort::High);
    let ids = model.tokenize(&r).unwrap();
    assert_eq!(ids.len(), model.count(&r).unwrap());
    assert_eq!(model.decode(&ids).unwrap(),"<|im_start|>system rules<|im_end|><|im_start|>user 杭州<|im_end|><|im_start|>assistant<think>");
    assert!(model.tokenize(&Request::tokens(vec![300_000])).is_err());
    assert_eq!(
        model.tokenize(&Request::tokens(vec![1, 2, 3])).unwrap(),
        vec![1, 2, 3]
    );
    let p = tmp.path().join("draft/config.json");
    let mut bad: Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
    bad["dflash_config"]["target_layer_ids"] = json!([39]);
    fs::write(&p, bad.to_string()).unwrap();
    let bad = Model::prepare(Config::new(tmp.path()).with_draft(tmp.path().join("draft")));
    assert!(
        bad.is_err(),
        "cannot read the next-layer mix after the final layer"
    );
}

#[test]
fn confirmed_ids_exclude_trailing_batch_after_stop() {
    let tmp = tempfile::tempdir().unwrap();
    synthetic_snapshot(tmp.path());
    let codec =
        bq_tokenizer::Codec::directory(tmp.path(), Family::Qwen4, &[248044, 248046]).unwrap();
    let mut req = Request::user("prompt");
    req.stop = vec!["END".into()];
    let mut decoder = Decoder::new(&req, Family::Qwen4, true, None);
    let one = codec.encode("why</think>你好E").unwrap();
    let two = codec.encode("NDignored").unwrap();
    let a = decoder.tokens(&one, &codec).unwrap();
    let b = decoder.tokens(&two, &codec).unwrap();
    assert!(
        matches!(a.as_slice(),[Event::Delta{reasoning,..},Event::Delta{text,..}] if text=="你好" && reasoning=="why")
    );
    assert!(
        matches!(b.as_slice(),[Event::Delta{ids,text,..}] if ids.as_slice()==&two[..2] && text.is_empty())
    );
    assert_eq!(decoder.tokens as usize, one.len() + 2);
    let mut reason = FinishReason::Length;
    let (_, stop) = decoder.finish(1, &mut reason).unwrap();
    assert_eq!(reason, FinishReason::Stop);
    assert_eq!(stop.as_deref(), Some("END"));
}

#[test]
fn catalog_matches_compiled_graphs() {
    let catalog = capabilities().unwrap();
    assert_eq!(catalog.len(), Family::ALL.len());
    for family in Family::ALL {
        let entry = catalog.iter().find(|c| c.name == family.name()).unwrap();
        assert!(entry.native_context > 0 && entry.maximum_context >= entry.native_context);
        assert!(
            entry.layers > 0 && entry.hidden > 0 && entry.kv_formats.iter().any(|s| s == "bf16")
        );
        if family == Family::Qwen4 {
            assert_eq!(entry.maximum_context, 1_048_576);
            assert!(entry.experts && entry.recurrent && entry.sparse_kv && entry.streamed_table);
        }
    }
}

#[test]
fn padded_vocab_masks_and_streamed_tool_arguments() {
    use bq_sampling::{Factory, Plan};
    use std::sync::Arc;
    let dir = tempfile::tempdir().unwrap();
    synthetic_snapshot(dir.path());
    let codec = Arc::new(
        bq_tokenizer::Codec::directory(dir.path(), Family::Qwen4, &[248044, 248046]).unwrap(),
    );
    let factory = Factory::new(codec.clone(), 248320).unwrap();
    let mut r = Request::user("choose");
    r.tools.push(Tool{name:"read".into(),description:"".into(),
        parameters:json!({"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false})});
    r.tool_choice = ToolChoice::Required;
    let mut matcher = factory
        .start(Plan::for_request(&r).unwrap().unwrap())
        .unwrap();
    let m = matcher.masks(&[], &[]).unwrap();
    assert_eq!(m.words.len(), 248320 / 32);
    assert_eq!(m.words.last(), Some(&0));
    let mut decoder = Decoder::new(&r, Family::Qwen4, false, Some(matcher));
    let ids = codec
        .encode(r#"{"name":"read","arguments":{"n":23}}"#)
        .unwrap();
    for chunk in ids.chunks(3) {
        let result = decoder.tokens(chunk, &codec).unwrap();
        assert!(matches!(result.as_slice(),[Event::Delta{text,..}] if text.is_empty()));
    }
    let m = decoder
        .constraint
        .as_mut()
        .unwrap()
        .masks(&[], &[])
        .unwrap();
    assert_ne!(m.words[248046 / 32] & (1 << (248046 % 32)), 0);
    let mut reason = FinishReason::Stop;
    let (events, _) = decoder.finish(12, &mut reason).unwrap();
    assert_eq!(reason, FinishReason::ToolCalls);
    assert!(
        matches!(events.as_slice(),[Event::ToolCall{call}] if call.name=="read" && call.arguments["n"]==23)
    );
}

#[test]
fn gguf_directory_recovers_vocabulary_and_refuses_ambiguous_quantization() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    synthetic_snapshot(root);
    let dir = root.join("gguf");
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("config.json"), "{}").unwrap();
    let kind = |data: &mut Vec<u8>, t: u32| data.extend(t.to_le_bytes());
    let text = |data: &mut Vec<u8>, s: &str| {
        data.extend((s.len() as u64).to_le_bytes());
        data.extend(s.as_bytes());
    };
    let mut data = b"GGUF".to_vec();
    kind(&mut data, 3);
    data.extend(0u64.to_le_bytes());
    data.extend(15u64.to_le_bytes());
    for (k, v) in [
        ("general.architecture", "qwen4exp"),
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "qwen4"),
        (
            "tokenizer.chat_template",
            "{% for m in messages %}<|im_start|>{{m.content}}<|im_end|>{% endfor %}",
        ),
    ] {
        text(&mut data, k);
        kind(&mut data, 8);
        text(&mut data, v);
    }
    for (k, v) in [
        ("qwen4exp.block_count", 40),
        ("qwen4exp.embedding_length", 2048),
        ("qwen4exp.context_length", 1048576),
        ("qwen4exp.attention.head_count", 16),
        ("qwen4exp.attention.head_count_kv", 2),
        ("qwen4exp.attention.key_length", 256),
        ("qwen4exp.expert_count", 256),
        ("tokenizer.ggml.eos_token_id", 248046),
    ] {
        text(&mut data, k);
        kind(&mut data, 4);
        kind(&mut data, v);
    }
    let vocab: Value =
        serde_json::from_slice(&fs::read(root.join("tokenizer.json")).unwrap()).unwrap();
    let mut words = vec![None; 248320];
    for (name, id) in vocab["model"]["vocab"].as_object().unwrap() {
        words[id.as_u64().unwrap() as usize] = Some(name.as_str());
    }
    for (field, ty, count) in [
        ("tokens", 8, words.len()),
        ("token_type", 5, words.len()),
        ("merges", 8, 0),
    ] {
        text(&mut data, &format!("tokenizer.ggml.{field}"));
        kind(&mut data, 9);
        kind(&mut data, ty);
        data.extend((count as u64).to_le_bytes());
        for (i, w) in words.iter().enumerate().take(count) {
            if ty == 8 {
                if let Some(word) = *w {
                    text(&mut data, word)
                } else {
                    text(&mut data, &format!("<slot{i}>"))
                }
            } else {
                kind(
                    &mut data,
                    if i < 256 {
                        1
                    } else if w.is_some() {
                        3
                    } else {
                        5
                    },
                );
            }
        }
    }
    let path = dir.join("mock.gguf");
    fs::write(&path, data).unwrap();
    let model = Model::prepare(Config::new(&dir).with_draft(root.join("draft"))).unwrap();
    let ids = model.tokenize(&Request::user("汉字 123")).unwrap();
    assert_eq!(
        model.decode(&ids).unwrap(),
        "<|im_start|>汉字 123<|im_end|>"
    );
    assert_eq!(model.format(), "gguf");
    fs::hard_link(&path, dir.join("other.gguf")).unwrap();
    assert!(Config::new(dir).files.resolve().is_err());
}

#[test]
fn quantization_metadata_is_separate_from_the_container() {
    let tmp = tempfile::tempdir().unwrap();
    synthetic_snapshot(tmp.path());
    let first = Model::prepare(Config::new(tmp.path())).unwrap();
    assert_eq!(
        (first.format(), first.encoding()),
        ("safetensors", "mlx-affine-4bit")
    );
    let p = tmp.path().join("config.json");
    let mut config: Value = serde_json::from_slice(&fs::read(&p).unwrap()).unwrap();
    config.as_object_mut().unwrap().remove("quantization");
    config["torch_dtype"] = "bfloat16".into();
    fs::write(&p, config.to_string()).unwrap();
    assert_eq!(
        Model::prepare(Config::new(tmp.path())).unwrap().encoding(),
        "bfloat16"
    );
    config["quantization_config"] =
        json!({"quant_method":"fp8","fmt":"e4m3","weight_block_size":[128,128]});
    fs::write(&p, config.to_string()).unwrap();
    assert_eq!(
        Model::prepare(Config::new(tmp.path())).unwrap().encoding(),
        "fp8"
    );
    config["quantization_config"]["weight_block_size"] = json!([32, 128]);
    fs::write(&p, config.to_string()).unwrap();
    assert!(Model::prepare(Config::new(tmp.path())).is_err());
}
