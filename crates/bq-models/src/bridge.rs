use std::thread::Thread;

// The only cross-thread operation is a wake. No graph pointer escapes its
// owning worker, and no engine lock is needed on Metal's completion queue.
pub struct Wake(pub Thread);
impl Wake {
    fn notify(&self) {
        self.0.unpark()
    }
}

#[cxx::bridge(namespace = "bq")]
pub mod ffi {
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

    #[derive(Debug, Clone)]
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

    #[derive(Default)]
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
        pub thinking_returns: bool,
        pub thinking_header: bool,
        pub progress: bool,
        pub deadline_ms: f64,
        pub budget: u32,
        pub thinking_end: Vec<u32>,
        pub also_ends: u32,
        pub thinking_start: Vec<u32>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum SignalKind {
        Start,
        Progress,
        Tokens,
        Mask,
        Done,
        Error,
    }

    #[derive(Debug)]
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

    #[derive(Debug, Default)]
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
        pub hits: u64,
        pub reused: u64,
        pub disk_tokens: u64,
        pub memory: u64,
        pub peak: u64,
        pub budget: u64,
        pub cache: u64,
        pub disk: u64,
        pub prefill: u64,
        pub decode: u64,
        pub width: u32,
        pub ple_hits: u64,
        pub ple_reads: u64,
        pub expert_hits: u64,
        pub expert_reads: u64,
    }

    extern "Rust" {
        type Wake;
        fn notify(self: &Wake);
    }
    unsafe extern "C++" {
        include!("bq-models/bridge/runtime.hpp");
        type Runtime;
        fn capabilities() -> Result<Vec<Capabilities>>;
        fn inspect(root: &str, adapter: &str, context: u32) -> Result<Info>;
        fn check_files(root: &str, target: &str, vision: &str, draft: bool) -> Result<()>;
        fn recognize(target: &str, vision: &str, config: &str, draft: &str) -> Result<String>;
        fn open(options: &Options, wake: Box<Wake>) -> Result<UniquePtr<Runtime>>;
        fn submit(self: Pin<&mut Runtime>, job: &Job) -> Result<()>;
        fn tick(self: Pin<&mut Runtime>) -> Result<f64>;
        fn drain(self: Pin<&mut Runtime>) -> Result<Vec<Signal>>;
        fn cancel(self: Pin<&mut Runtime>, id: u64, stop: bool) -> Result<()>;
        fn supply(self: Pin<&mut Runtime>, id: u64, words: &[u32], forced: &[u32]) -> Result<()>;
        fn counters(self: &Runtime) -> Result<Counters>;
        fn idle(self: &Runtime) -> bool;
        fn flush(self: Pin<&mut Runtime>) -> Result<bool>;
        fn close(self: Pin<&mut Runtime>, purge: bool) -> Result<()>;
    }
}
