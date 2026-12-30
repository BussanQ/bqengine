//! In-process model graphs. One single-owner runtime per model.
#[cfg(target_os = "macos")]
extern crate bq_graph_sys;
#[cfg(target_os = "macos")]
mod bridge;
#[cfg(target_os = "macos")]
pub use bridge::{ffi::*, Wake};

#[cfg(all(target_os = "macos", test))]
mod tests {
    use super::*;
    #[test]
    fn metadata_only_match_and_refuse_wrong_draft() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("config.json");
        let d = tmp.path().join("draft.json");
        let config = serde_json::json!({"model_type":"qwen4_exp","text_config":{
            "model_type":"qwen4_exp_text","hidden_size":2048,"num_hidden_layers":40,
            "max_position_embeddings":1048576,"num_attention_heads":16,"num_key_value_heads":2,
            "head_dim":256,"vocab_size":248320,"num_experts":256}});
        std::fs::write(&p, config.to_string()).unwrap();
        let file = p.to_str().unwrap();
        assert_eq!(
            recognize("gguf", "none", file, "").unwrap(),
            "Qwen4-35B-A3B"
        );
        std::fs::write(
            &d,
            r#"{"architectures":["DFlash2DraftModel"],"hidden_size":128}"#,
        )
        .unwrap();
        assert!(recognize("gguf", "none", file, d.to_str().unwrap()).is_err());
        assert!(inspect(tmp.path().to_str().unwrap(), "", 0).is_err());
    }
}
