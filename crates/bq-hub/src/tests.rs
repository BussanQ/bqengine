use super::*;
fn dummy_tensor(name: &str) -> Vec<u8> {
    let json = json!({name:{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}).to_string();
    [
        (json.len() as u64).to_le_bytes().as_slice(),
        json.as_bytes(),
        &[0, 0],
    ]
    .concat()
}

#[test]
fn mixed_safetensors_and_truncation() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path();
    let t = dir.join("model-00001-of-00002.safetensors");
    let v = dir.join("model-00002-of-00002.safetensors");
    fs::write(&t, dummy_tensor("model.language_model.weight")).unwrap();
    fs::write(&v, dummy_tensor("model.visual.blocks.0.weight")).unwrap();
    assert_eq!(
        safetensors_parts(dir, false).unwrap(),
        (vec![t.clone()], vec![v])
    );
    fs::write(&t, [0xff; 8]).unwrap();
    assert!(safetensors_parts(dir, false).is_err());
}

#[test]
fn explicit_draft_and_private_cache_namespaces() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("config.json"), "{}").unwrap();
    fs::write(dir.join("model.safetensors"), dummy_tensor("draft")).unwrap();
    let hub = Hub::default();
    let local = hub
        .resolve_draft(Family::Inkling, Some(dir), &[], |_| Ok(()))
        .unwrap();
    assert_eq!(local, dir);
    assert!(hub
        .resolve_draft(Family::Inkling, Some(dir), &[], |_| anyhow::bail!(
            "wrong layers"
        ))
        .is_err());
    let (a, key) = cache_location(dir, &"0".repeat(64)).unwrap();
    let (b, key2) = cache_location(dir, &"a".repeat(64)).unwrap();
    assert_ne!(a, b);
    assert_eq!(key, key2);
    assert_eq!(fs::read(key).unwrap().len(), 44);
    assert!(cache_location(dir, "../").is_err());
}

#[test]
fn every_family_has_a_draft() {
    let mut names = BTreeSet::new();
    for f in Family::ALL {
        assert!(names.insert(f.name()));
        assert_eq!(Family::named(f.name()).unwrap(), f);
        assert!(f.draft().contains('/'));
    }
}

#[cfg(target_os = "macos")]
#[test]
fn synthetic_gguf_config_without_tensor_data() {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend(10u64.to_le_bytes());
    fn text(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }
    text(&mut bytes, "general.architecture");
    bytes.extend(8u32.to_le_bytes());
    text(&mut bytes, "qwen4exp");
    for (k, v) in [
        ("block_count", 40u32),
        ("embedding_length", 2048),
        ("context_length", 1048576),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("expert_count", 256),
        ("nextn_predict_layers", 0),
    ] {
        text(&mut bytes, &format!("qwen4exp.{k}"));
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(v.to_le_bytes());
    }
    text(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend(9u32.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(4u64.to_le_bytes());
    for s in ["a", "b", "c", "d"] {
        text(&mut bytes, s);
    }
    let g = Gguf::parse(&bytes).unwrap();
    let (family, config) = config::gguf(&g).unwrap();
    assert_eq!(family, Family::Qwen4);
    assert_eq!(config["text_config"]["vocab_size"], 4);
    let temp = tempfile::tempdir().unwrap();
    let p = temp.path().join("model.gguf");
    fs::write(&p, &bytes).unwrap();
    let err = ModelFiles::new(p).resolve().unwrap_err();
    assert!(format!("{err:#}").contains("vocab"), "{err:#}");
}

#[test]
fn language_only_snapshot_can_skip_a_vision_shard() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let file = dir.join("text.safetensors");
    fs::write(&file, dummy_tensor("model.language_model.weight")).unwrap();
    let index = json!({"weight_map":{"model.language_model.weight":"text.safetensors","vision_tower.blocks.0":"vision.safetensors"}});
    fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    assert!(safetensors_parts(dir, false).is_err());
    assert_eq!(safetensors_parts(dir, true).unwrap(), (vec![file], vec![]));
}
