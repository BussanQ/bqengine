use crate::{MediaLimits, ModelFiles, QueueLimits};
use anyhow::{ensure, Result};
use bq_hub::{cache_location, text_path, Assembly};
use bq_models::Options;
pub use bq_models::AUTO_DISK_BYTES;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Duration};

#[derive(Debug, Clone, Copy, Default)]
#[repr(u8)]
pub enum Kv {
    #[default]
    Int8 = 1,
    Bf16 = 2,
    Nvfp4 = 3,
    Q4 = 4,
}
#[derive(Debug, Clone, Copy, Default)]
#[repr(u8)]
pub enum Activations {
    #[default]
    Model = 0,
    Off = 1,
    On = 2,
    EveryStep = 3,
}
pub use bq_dflash::VerifyRows as Verification;
#[derive(Debug, Clone, Copy, Default)]
pub enum Residency {
    #[default]
    Auto,
    Resident,
    Stream {
        bytes: u64,
    },
}
impl Residency {
    fn bytes(self) -> Result<u64> {
        Ok(match self {
            Self::Auto => 0,
            Self::Resident => u64::MAX,
            Self::Stream { bytes } => {
                ensure!((1..u64::MAX).contains(&bytes), "invalid streaming budget");
                bytes
            }
        })
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub files: ModelFiles,
    pub chat_template_file: Option<PathBuf>,
    /// Zero selects the maximum context the memory plan and model allow.
    pub context: u32,
    pub lanes: u32,
    pub queue: QueueLimits,
    pub media: MediaLimits,
    /// Zero uses the system's safe working set.
    pub memory_bytes: u64,
    /// Automatic local SSD quota by default. Zero disables SSD caching.
    pub disk_bytes: u64,
    pub disk_write_bytes_per_day: u64,
    /// None with a positive disk budget enables temporary storage only.
    pub cache_dir: Option<PathBuf>,
    pub kv: Kv,
    pub exact_cached_states: bool,
    pub bf16_state: bool,
    pub verify: Verification,
    pub activations: Activations,
    pub quantize_f16: bool,
    pub ple: Residency,
    pub experts: Residency,
    pub expert_file_cache: bool,
    pub sparse_kv_bytes: u64,
    pub force_spill: bool,
    pub decode_share: f64,
    pub long_prompt_share: f64,
    pub idle_release: Option<Duration>,
    pub gpu_share: u32,
}
impl Config {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            files: ModelFiles::new(path),
            chat_template_file: None,
            context: 0,
            lanes: 4,
            queue: QueueLimits::default(),
            media: MediaLimits::default(),
            memory_bytes: 0,
            disk_bytes: AUTO_DISK_BYTES,
            disk_write_bytes_per_day: 0,
            cache_dir: None,
            kv: Kv::Int8,
            exact_cached_states: false,
            bf16_state: false,
            verify: Verification::Auto,
            activations: Activations::Model,
            quantize_f16: false,
            ple: Residency::Auto,
            experts: Residency::Auto,
            expert_file_cache: false,
            sparse_kv_bytes: 0,
            force_spill: false,
            decode_share: 0.5,
            long_prompt_share: 0.35,
            idle_release: Some(Duration::from_secs(600)),
            gpu_share: 100,
        }
    }
    pub fn with_draft(mut self, dir: impl Into<PathBuf>) -> Self {
        self.files.draft = Some(dir.into());
        self
    }
    pub fn validate(&self) -> Result<()> {
        ensure!((1..=64).contains(&self.lanes), "lanes must be 1 to 64");
        ensure!(self.context <= 1_048_576, "context exceeds 1M");
        ensure!(
            self.decode_share >= 0.
                && self.decode_share.is_finite()
                && self.long_prompt_share > 0.0
                && self.long_prompt_share <= 1.0,
            "invalid prefill/decode scheduling share"
        );
        ensure!(
            (50..=100).contains(&self.gpu_share),
            "gpu share must be 50 to 100"
        );
        ensure!(
            self.idle_release.is_none_or(|d| !d.is_zero()),
            "idle release must be positive"
        );
        ensure!(
            self.disk_bytes > 0
                || (self.cache_dir.is_none()
                    && self.disk_write_bytes_per_day == 0
                    && !self.force_spill),
            "disk cache features require a positive disk budget"
        );
        self.ple.bytes()?;
        self.experts.bytes()?;
        self.queue.validate()?;
        self.media.validate()
    }
    pub(crate) fn options(&self, assembly: &Assembly) -> Result<Options> {
        let identity = format!(
            "{:x}",
            Sha256::digest(format!(
                "bq-v1|{}|{}|{:?}|{:?}|{}|{}|{}|{}",
                assembly.identity,
                self.context,
                self.kv,
                self.activations,
                self.bf16_state,
                self.exact_cached_states,
                self.quantize_f16,
                assembly
                    .loop_adapter
                    .as_deref()
                    .map(text_path)
                    .transpose()?
                    .unwrap_or("")
            ))
        );
        let (cache_dir, key_file) = if let Some(root) = &self.cache_dir {
            let (d, k) = cache_location(root, &identity)?;
            (text_path(&d)?.into(), text_path(&k)?.into())
        } else {
            (String::new(), String::new())
        };
        Ok(Options {
            root: text_path(assembly.root())?.into(),
            loop_adapter: assembly
                .loop_adapter
                .as_deref()
                .map(text_path)
                .transpose()?
                .unwrap_or("")
                .into(),
            key_file,
            cache_dir,
            build: concat!("bq-engine-", env!("CARGO_PKG_VERSION"), "-g1").into(),
            memory: self.memory_bytes,
            disk: self.disk_bytes,
            disk_writes: self.disk_write_bytes_per_day,
            context: self.context,
            lanes: self.lanes,
            patch_limit: self.media.patches,
            video_bytes: self.media.rgb_bytes as u64,
            kv: self.kv as u8,
            exact: self.exact_cached_states,
            bf16_state: self.bf16_state,
            verify_all: matches!(self.verify, Verification::All),
            activations: self.activations as u8,
            quantize_f16: self.quantize_f16,
            ple_bytes: self.ple.bytes()?,
            expert_bytes: self.experts.bytes()?,
            expert_file_cache: self.expert_file_cache,
            sparse_kv_bytes: self.sparse_kv_bytes,
            spill: self.force_spill,
            decode_share: self.decode_share,
            long_share: self.long_prompt_share,
            idle_release_secs: self
                .idle_release
                .map(|d| d.as_secs_f64())
                .unwrap_or(f64::INFINITY),
            gpu_share: self.gpu_share,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refuses_invalid_memory_and_scheduler_options_before_open() {
        let mut c = Config::new("unused");
        c.validate().unwrap();
        c.lanes = 65;
        assert!(c.validate().is_err());
        c.lanes = 1;
        assert_eq!(c.disk_bytes, bq_models::AUTO_DISK_BYTES);
        c.disk_bytes = 0;
        c.cache_dir = Some("unused".into());
        assert!(c.validate().is_err());
        c.disk_bytes = 1 << 30;
        c.validate().unwrap();
        c.ple = Residency::Stream { bytes: 0 };
        assert!(c.validate().is_err());
    }
}
