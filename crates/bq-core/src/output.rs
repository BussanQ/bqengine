use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    Cancelled,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub cached_tokens: u32,
    pub reasoning_tokens: u32,
}
impl Usage {
    pub fn total(&self) -> u64 {
        u64::from(self.input_tokens) + u64::from(self.output_tokens)
    }
}

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
pub struct Metrics {
    pub queue_ms: f64,
    pub first_token_ms: Option<f64>,
    pub elapsed_ms: f64,
    pub draft_tokens: u32,
    pub accepted_draft_tokens: u32,
    pub verification_cycles: u32,
    pub draft_acceptance: Option<f64>,
    pub disk_cached_tokens: u32,
}

/// IDs are emitted exactly once, after verification. Text may lag its IDs when a
/// code point or possible stop marker spans tokens. Draft branches are private.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    Start {
        id: u64,
        input_tokens: u32,
    },
    Progress {
        processed: u32,
    },
    Delta {
        ids: Vec<u32>,
        text: String,
        reasoning: String,
    },
    /// A streamed preview. Only ToolCall contains validated arguments.
    ToolStart {
        id: String,
        name: String,
    },
    ToolArguments {
        delta: String,
    },
    ToolCall {
        call: ToolCall,
    },
    Done {
        reason: FinishReason,
        usage: Usage,
        metrics: Metrics,
        stop_sequence: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Response {
    pub id: u64,
    pub text: String,
    pub reasoning: String,
    pub ids: Vec<u32>,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: FinishReason,
    pub usage: Usage,
    pub metrics: Metrics,
    pub stop_sequence: Option<String>,
}

#[derive(Default)]
pub struct Collector {
    id: Option<u64>,
    text: String,
    reasoning: String,
    ids: Vec<u32>,
    tools: Vec<ToolCall>,
    finished: bool,
}

impl Collector {
    pub fn push(&mut self, event: &Event) -> Result<Option<Response>> {
        ensure!(!self.finished, "event after completion");
        match event {
            Event::Start { id, .. } => {
                ensure!(self.id.is_none(), "duplicate start");
                self.id = Some(*id);
            }
            Event::Progress { .. } => {}
            Event::ToolStart { .. } | Event::ToolArguments { .. } => {
                ensure!(self.id.is_some(), "tool preview before start");
            }
            Event::Delta {
                ids,
                text,
                reasoning,
            } => {
                ensure!(self.id.is_some(), "delta before start");
                self.ids.extend_from_slice(ids);
                self.text.push_str(text);
                self.reasoning.push_str(reasoning);
            }
            Event::ToolCall { call } => {
                ensure!(self.id.is_some(), "tool call before start");
                self.tools.push(call.clone());
            }
            Event::Done {
                reason,
                usage,
                metrics,
                stop_sequence,
            } => {
                let id = self
                    .id
                    .ok_or_else(|| anyhow::anyhow!("completion before start"))?;
                self.finished = true;
                return Ok(Some(Response {
                    id,
                    text: std::mem::take(&mut self.text),
                    reasoning: std::mem::take(&mut self.reasoning),
                    ids: std::mem::take(&mut self.ids),
                    tool_calls: std::mem::take(&mut self.tools),
                    finish_reason: *reason,
                    usage: *usage,
                    metrics: *metrics,
                    stop_sequence: stop_sequence.clone(),
                }));
            }
        }
        Ok(None)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Status {
    pub model: String,
    pub family: String,
    pub context: u32,
    pub vocabulary: u32,
    pub lanes: u32,
    pub queued: usize,
    pub active: usize,
    pub submitted: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub failed: u64,
    pub timeouts: u64,
    #[serde(default)]
    pub suspensions: u64,
    #[serde(default)]
    pub resumptions: u64,
    #[serde(default)]
    pub replayed_tokens: u64,
    /// CPU tokenization reuse, independent of device-side cache hits.
    #[serde(default)]
    pub tokenizer_prefix_tokens: u64,
    #[serde(default)]
    pub reused_turn_tokens: u64,
    pub cache_hits: u64,
    pub reused_tokens: u64,
    pub reused_disk_tokens: u64,
    pub memory_bytes: u64,
    pub memory_budget: u64,
    pub peak_memory_bytes: u64,
    pub ple_hits: u64,
    pub ple_reads: u64,
    pub expert_hits: u64,
    pub expert_reads: u64,
    pub cache_bytes: u64,
    pub cache_disk_bytes: u64,
    #[serde(default)]
    pub cache_disk_limit: u64,
    pub memory_pressure: bool,
    pub prefill_batches: u64,
    pub decode_batches: u64,
    pub max_batch_width: u32,
    pub closed: bool,
}
