//! BQEngine's embeddable API. The host owns transport, credentials, tool
//! execution and UI. One Engine shares one model and GPU memory plan.
//!
//! On Apple Silicon, Config and Engine provide continuous batching. The
//! local module also exposes the direct Rust GGUF path with optional draft.
pub use bq_core::*;
pub use bq_hub::{Hub, ModelFiles};
pub use bq_sampling::validate_request;
pub use bq_scheduler::{Cancellation, Limits as QueueLimits, Stream};
pub use bq_vision::Limits as MediaLimits;

#[cfg(target_os = "macos")]
mod calls;
#[cfg(target_os = "macos")]
mod config;
#[cfg(target_os = "macos")]
mod decode;
#[cfg(target_os = "macos")]
mod engine;
#[cfg(target_os = "macos")]
mod graph;
#[cfg(target_os = "macos")]
pub mod local;
#[cfg(target_os = "macos")]
pub use config::*;
#[cfg(target_os = "macos")]
pub use engine::{Engine, Model};

#[cfg(all(test, target_os = "macos"))]
mod fixtures;

#[cfg(target_os = "macos")]
pub use bq_models::Capabilities;

/// Supported layouts built into this binary, without opening a device or model.
#[cfg(target_os = "macos")]
pub fn capabilities() -> anyhow::Result<Vec<Capabilities>> {
    bq_models::capabilities()
}
