//! Values owned by the model worker and the Rust request frontend.
pub const AUTO_DISK_BYTES: u64 = u64::MAX;

#[derive(Debug, Clone)]
pub struct Options {
    pub root: String,
    pub loop_adapter: String,
    pub key_file: String,
    pub cache_dir: String,
    pub build: String,
    pub memory: u64,
    pub disk: u64,
    pub disk_writes: u64,
    pub context: u32,
    pub lanes: u32,
    pub patch_limit: u32,
    pub video_bytes: u64,
    pub kv: u8,
    pub exact: bool,
    pub bf16_state: bool,
    pub verify_all: bool,
    pub activations: u8,
    pub quantize_f16: bool,
    pub ple_bytes: u64,
    pub expert_bytes: u64,
    pub expert_file_cache: bool,
    pub sparse_kv_bytes: u64,
    pub spill: bool,
    pub decode_share: f64,
    pub long_share: f64,
    pub idle_release_secs: f64,
    pub gpu_share: u32,
}

#[derive(Debug, Clone)]
pub struct Capabilities {
    pub name: String,
    pub native_context: u32,
    pub maximum_context: u32,
    pub vocabulary: u32,
    pub hidden: u32,
    pub layers: u32,
    pub experts: bool,
    pub streamed_table: bool,
    pub sparse_kv: bool,
    pub recurrent: bool,
    pub lora: bool,
    pub kv_formats: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct Info {
    pub name: String,
    pub family: String,
    pub context: u32,
    pub vocabulary: u32,
    pub stops: Vec<u32>,
    pub vision: bool,
    pub patch_size: u32,
    pub row_breaks: bool,
    pub video_pool: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    pub offset: u32,
    pub tokens: u32,
    pub h: u32,
    pub w: u32,
    pub lo: u64,
    pub hi: u64,
    pub content_h: u32,
    pub content_w: u32,
    pub frames: u32,
    pub pool: u32,
}

#[derive(Debug, Default)]
pub struct Job {
    pub id: u64,
    pub prompt: Vec<u32>,
    pub head: u32,
    pub tail: u32,
    pub images: Vec<Image>,
    pub pixels: Vec<u8>,
    pub max_tokens: u32,
    pub priority: u8,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub presence: f32,
    pub frequency: f32,
    pub repetition: f32,
    pub min_p: f32,
    pub seed: u64,
    pub salt_lo: u64,
    pub salt_hi: u64,
    pub constrained: bool,
    pub ignore_eos: bool,
    pub strict_thinking: bool,
    pub thinking_returns: bool,
    pub thinking_header: bool,
    pub progress: bool,
    pub deadline_ms: f64,
    pub budget: u32,
    pub thinking_end: Vec<u32>,
    pub also_ends: u32,
    pub thinking_start: Vec<u32>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum SignalKind {
    #[default]
    Start,
    Progress,
    Tokens,
    Mask,
    Done,
    Error,
}

#[derive(Debug, Default)]
pub struct Signal {
    pub id: u64,
    pub kind: SignalKind,
    pub tokens: Vec<u32>,
    pub parents: Vec<u32>,
    pub message: String,
    pub count: u32,
    pub disk: u32,
    pub reason: u8,
    pub drafted: u32,
    pub accepted: u32,
    pub cycles: u32,
    pub deduplicated: u32,
}

#[derive(Debug, Clone, Default)]
pub struct Counters {
    pub context: u32,
    pub lanes: u32,
    pub active: u32,
    pub pressure: bool,
    pub submitted: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub failed: u64,
    pub timeouts: u64,
    pub suspensions: u64,
    pub resumptions: u64,
    pub replayed_tokens: u64,
    pub hits: u64,
    pub reused: u64,
    pub disk_tokens: u64,
    pub memory: u64,
    pub peak: u64,
    pub budget: u64,
    pub cache: u64,
    pub disk: u64,
    pub disk_limit: u64,
    pub prefill: u64,
    pub decode: u64,
    pub width: u32,
    pub ple_hits: u64,
    pub ple_reads: u64,
    pub expert_hits: u64,
    pub expert_reads: u64,
}
