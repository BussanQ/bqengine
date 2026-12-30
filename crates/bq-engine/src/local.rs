//! Low-level single-stream Rust/Metal sessions for direct GGUF execution,
//! target-only comparison, kernel selection and the fixed-ID benchmark.
use anyhow::{ensure, Result};
pub use bq_cache::CacheConfig;
pub use bq_formats::{DFlash2, Weights};
pub use bq_metal::text::{
    Activations, CacheReport, Inkling, KernelMode, KvFormat, Prediction, Session, Verification,
    VerifyRows, MAX_CONTEXT,
};

pub struct LocalConfig {
    pub context: usize,
    pub ple_rows: usize,
    pub kv: KvFormat,
    pub limit: Option<usize>,
    pub activations: Activations,
    pub kernels: KernelMode,
    pub temperature: f32,
    pub seed: u64,
}

impl Default for LocalConfig {
    fn default() -> Self {
        Self {
            context: 8192,
            ple_rows: 65536,
            kv: KvFormat::Bf16,
            limit: None,
            activations: Activations::Bf16,
            kernels: KernelMode::Auto,
            temperature: 0.,
            seed: 0,
        }
    }
}

pub enum LocalSession<'a> {
    Qwen(Box<Session<'a>>),
    Inkling(Box<Inkling<'a>>),
}
impl LocalSession<'_> {
    pub fn begin(&mut self, prompt: &[u32]) -> Result<(Prediction, CacheReport)> {
        match self {
            Self::Qwen(s) => s.begin_streaming(prompt),
            Self::Inkling(s) => s.begin(prompt),
        }
    }
    pub fn advance(
        &mut self,
        anchor: u32,
        n: usize,
        mode: VerifyRows,
        stop: impl Fn(u32) -> bool,
    ) -> Result<Vec<Prediction>> {
        match self {
            Self::Qwen(s) => s.advance(anchor, n, mode, stop),
            Self::Inkling(s) => s.advance(anchor, n, mode, stop),
        }
    }
    pub fn verification(&self) -> Verification {
        match self {
            Self::Qwen(s) => s.verification(),
            Self::Inkling(s) => s.verification(),
        }
    }
    pub fn ple_stats(&self) -> (usize, usize) {
        match self {
            Self::Qwen(s) => s.ple_stats(),
            Self::Inkling(_) => (0, 0),
        }
    }
    pub fn metal_bytes(&self) -> (usize, usize) {
        match self {
            Self::Qwen(s) => s.metal_bytes(),
            Self::Inkling(s) => {
                let b = s.metal_bytes();
                (b, b)
            }
        }
    }
    pub fn metal_peak_bytes(&self) -> usize {
        match self {
            Self::Qwen(s) => s.metal_peak_bytes(),
            Self::Inkling(s) => s.metal_peak_bytes(),
        }
    }
    pub fn mapped_expert_bytes(&self) -> usize {
        match self {
            Self::Qwen(s) => s.mapped_expert_bytes(),
            Self::Inkling(s) => s.mapped_expert_bytes(),
        }
    }
}

impl<'a> LocalSession<'a> {
    pub fn load(model: &'a Weights, draft: Option<&DFlash2>, cfg: LocalConfig) -> Result<Self> {
        ensure!((1..=MAX_CONTEXT).contains(&cfg.context), "invalid context");
        let arch = model.header().architecture.as_deref();
        ensure!(
            matches!(arch, Some("qwen4exp" | "inkling2_loop")),
            "unsupported direct model"
        );
        if arch == Some("inkling2_loop") {
            let mut s = Inkling::load_with_kernels(
                model,
                cfg.context,
                draft,
                cfg.kv,
                cfg.limit,
                cfg.activations,
                cfg.kernels,
            )?;
            s.set_sampling(cfg.temperature, cfg.seed)?;
            Ok(Self::Inkling(Box::new(s)))
        } else {
            let mut s = Session::load_with_kernels(
                model,
                cfg.context,
                cfg.ple_rows,
                draft,
                cfg.kv,
                cfg.limit,
                cfg.activations,
                cfg.kernels,
            )?;
            s.set_sampling(cfg.temperature, cfg.seed)?;
            Ok(Self::Qwen(Box::new(s)))
        }
    }
    pub fn configure_cache(&mut self, cfg: CacheConfig, spacing: usize) -> Result<()> {
        match self {
            Self::Qwen(s) => s.configure_cache(cfg, spacing),
            Self::Inkling(s) => s.configure_cache(cfg, spacing),
        }
    }
    pub fn finish_cache_write(&mut self, report: &mut CacheReport) -> Result<()> {
        if let Self::Qwen(s) = self {
            s.finish_cache_write(report)?;
        }
        Ok(())
    }
    pub fn uses_packed_tiles(&self) -> bool {
        match self {
            Self::Qwen(s) => s.uses_packed_tiles(),
            Self::Inkling(s) => s.uses_packed_tiles(),
        }
    }
}
