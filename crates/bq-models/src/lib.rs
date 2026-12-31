//! In-process model graphs. One single-owner runtime per model.
mod descriptor;
mod weights;
pub use descriptor::{capabilities, check_files, inspect, recognize};
mod types;
pub use types::*;

#[cfg(target_os = "macos")]
mod gpu;
#[cfg(target_os = "macos")]
mod ops;
#[cfg(target_os = "macos")]
mod state;
mod abi {
    #![allow(dead_code)]
    include!(concat!(env!("OUT_DIR"), "/abi.rs"));
}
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

#[cfg(all(test, target_os = "macos"))]
mod physical {
    use crate::{
        descriptor::Descriptor,
        gpu::Gpu,
        weights::{self, Source},
    };
    use anyhow::Result;
    use std::path::PathBuf;
    #[test]
    #[ignore = "requires a local BQEngine assembly in BQ_MODEL_ROOT"]
    fn upload_weights() -> Result<()> {
        let root = PathBuf::from(std::env::var("BQ_MODEL_ROOT")?);
        let d = Descriptor::load(&root, "", 9216)?;
        let gpu = Gpu::new(27 << 30)?;
        let t = Source::target(&root, d.target == "gguf", d.shape)?;
        let f = Source::open(&root.join("draft"), false)?;
        let since = std::time::Instant::now();
        let draft = weights::draft(&f, d.shape, &d.draft)?.upload(&gpu, false)?;
        let target = weights::target(&t, d.shape)?.upload(&gpu, false)?;
        assert_eq!(target.layers.len(), d.shape.weight_layers());
        assert_eq!(draft.layers.len(), d.draft.layers);
        eprintln!(
            "Loaded {} in {:?}, {} MiB, peak {} MiB",
            d.info.name,
            since.elapsed(),
            gpu.memory.used.get() >> 20,
            gpu.memory.peak.get() >> 20
        );
        drop((draft, target));
        assert_eq!(gpu.memory.used.get(), 0);
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod dispatch_test;

#[cfg(target_os = "macos")]
mod runtime;
#[cfg(target_os = "macos")]
pub use runtime::{open, Runtime};
#[cfg(target_os = "macos")]
mod vision;
