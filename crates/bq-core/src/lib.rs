//! Transport-neutral inputs and confirmed generation events. No device dependency.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashSet, sync::Arc, time::Duration};

mod output;
pub use output::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Pdf,
    Video,
}

/// Owned, encoded content. A host resolves names, file paths and URLs before submission.
#[derive(Debug, Clone)]
pub struct Media {
    pub kind: MediaKind,
    pub data: Arc<[u8]>,
}

#[derive(Debug, Clone)]
pub enum Part {
    Text(String),
    Reasoning(String),
    Media(Media),
    ToolCall(ToolCall),
    ToolResult {
        id: String,
        content: String,
        is_error: bool,
    },
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub parts: Vec<Part>,
}

impl Message {
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            parts: vec![Part::Text(text.into())],
        }
    }
    pub fn user(text: impl Into<String>) -> Self {
        Self::text(Role::User, text)
    }
    pub fn system(text: impl Into<String>) -> Self {
        Self::text(Role::System, text)
    }
    pub fn assistant(text: impl Into<String>) -> Self {
        Self::text(Role::Assistant, text)
    }
}

#[derive(Debug, Clone)]
pub enum Input {
    /// Plain completion, with no implicit chat template.
    Text(String),
    Tokens(Vec<u32>),
    Chat(Vec<Message>),
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    Foreground,
    #[default]
    Normal,
    Background,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }
}
impl Sampling {
    /// Published sampling profile. The protocol layer supplies a new seed per request.
    pub fn for_family(family: Family) -> Self {
        let (temperature, top_p, top_k, min_p) = match family {
            Family::Inkling => (1., 1., 0, 0.),
            Family::Qwen35Moe => (0.6, 0.95, 20, 0.),
            Family::Nemo => (1., 1., 0, 0.005),
            Family::Muse => (1., 0.95, 64, 0.),
            _ => (1., 0.95, 20, 0.),
        };
        Self {
            temperature,
            top_p,
            top_k,
            min_p,
            ..Self::default()
        }
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.temperature == 0.0
                || (self.temperature.is_finite() && self.temperature >= f32::MIN_POSITIVE),
            "temperature must be zero or positive and finite"
        );
        ensure!(
            self.top_p > 0.0 && self.top_p <= 1.0 && (0.0..=1.0).contains(&self.min_p),
            "top_p must be in (0,1] and min_p in [0,1]"
        );
        ensure!(
            self.presence_penalty.abs() <= 2.0
                && self.frequency_penalty.abs() <= 2.0
                && self.repetition_penalty > 0.0
                && self.repetition_penalty.is_finite(),
            "invalid sampling penalties"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    pub name: String,
    /// Require the generated argument object to satisfy the declared schema.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub strict: bool,
    #[serde(default)]
    pub description: String,
    #[serde(default = "object_schema")]
    pub parameters: Value,
}
fn object_schema() -> Value {
    json!({"type":"object"})
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

#[derive(Debug, Clone)]
pub struct Request {
    pub input: Input,
    /// Upper bound including reasoning. By default use the space left after rendering.
    pub max_tokens: u32,
    pub sampling: Sampling,
    pub priority: Priority,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub thinking_budget: Option<u32>,
    pub chat_template_kwargs: serde_json::Map<String, Value>,
    pub preserve_thinking: Option<bool>,
    pub strict_thinking: bool,
    pub thinking_end_text: Option<String>,
    /// Omit the reasoning payload while still recording its usage.
    pub omit_thinking: bool,
    pub json_schema: Option<Value>,
    pub tools: Vec<Tool>,
    /// Original function declarations, in client order. None is the prompt
    /// head, Some(i) is a later declaration preceding message i.
    pub tool_declarations: Vec<(Option<usize>, Vec<Value>)>,
    /// Only the format supplied by the caller, for templates that read it.
    pub response_format: Option<Value>,
    pub tool_choice: ToolChoice,
    /// Allow more than one tool call in a turn. Named choices always select one.
    pub parallel_tool_calls: bool,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub cache_salt: String,
    pub timeout: Option<Duration>,
    pub report_progress: bool,
    /// Suppress the target's stop logits in unconstrained benchmark requests.
    pub ignore_eos: bool,
}

impl Request {
    pub fn new(input: Input) -> Self {
        Self {
            input,
            max_tokens: u32::MAX,
            sampling: Sampling::default(),
            priority: Priority::Normal,
            reasoning_effort: None,
            thinking_budget: None,
            chat_template_kwargs: Default::default(),
            preserve_thinking: None,
            strict_thinking: false,
            thinking_end_text: None,
            omit_thinking: false,
            json_schema: None,
            tools: Vec::new(),
            tool_declarations: Vec::new(),
            response_format: None,
            tool_choice: ToolChoice::Auto,
            parallel_tool_calls: true,
            stop: Vec::new(),
            stop_token_ids: Vec::new(),
            cache_salt: String::new(),
            timeout: None,
            report_progress: false,
            ignore_eos: false,
        }
    }
    pub fn chat(messages: Vec<Message>) -> Self {
        Self::new(Input::Chat(messages))
    }
    pub fn user(text: impl Into<String>) -> Self {
        Self::chat(vec![Message::user(text)])
    }
    pub fn prompt(text: impl Into<String>) -> Self {
        Self::new(Input::Text(text.into()))
    }
    pub fn tokens(ids: Vec<u32>) -> Self {
        Self::new(Input::Tokens(ids))
    }
    pub fn with_max_tokens(mut self, n: u32) -> Self {
        self.max_tokens = n;
        self
    }
    pub fn uses_tools(&self) -> bool {
        !self.tools.is_empty() && !matches!(self.tool_choice, ToolChoice::None)
    }
    pub fn constrained(&self) -> bool {
        self.json_schema.is_some()
            || (!self.tools.is_empty()
                && (self.tool_choice != ToolChoice::Auto
                    || !self.parallel_tool_calls
                    || self.tools.iter().any(|t| t.strict)))
    }

    pub fn validate(&self) -> Result<()> {
        self.sampling.validate()?;
        ensure!(self.max_tokens > 0, "max_tokens must be positive");
        ensure!(
            self.timeout
                .is_none_or(|d| !d.is_zero() && d <= Duration::from_secs(86400 * 365)),
            "timeout must be positive and at most one year"
        );
        ensure!(
            self.stop.len() <= 64 && self.stop.iter().all(|s| !s.is_empty() && s.len() <= 4096),
            "at most 64 nonempty stop sequences of up to 4096 bytes each"
        );
        ensure!(self.cache_salt.len() <= 4096, "cache_salt too long");
        ensure!(
            self.tools.is_empty() || matches!(self.input, Input::Chat(_)),
            "tool declarations require chat input"
        );
        ensure!(
            self.json_schema.is_none()
                || matches!(self.tool_choice, ToolChoice::None | ToolChoice::Auto),
            "cannot require a tool and a structured answer together"
        );
        ensure!(
            !self.constrained() || (self.stop.is_empty() && self.stop_token_ids.is_empty()),
            "stop sequences may interrupt a constrained response"
        );
        ensure!(
            !self.ignore_eos || !self.constrained(),
            "ignore_eos conflicts with a grammar"
        );
        if let Some(schema) = &self.json_schema {
            ensure!(
                schema.is_object() || schema.is_boolean(),
                "invalid JSON schema"
            );
        }
        let mut names = HashSet::new();
        ensure!(self.tools.len() <= 128, "at most 128 tools");
        for tool in &self.tools {
            ensure!(
                !tool.name.is_empty()
                    && tool.name.len() <= 128
                    && tool
                        .name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b)),
                "invalid tool name"
            );
            ensure!(
                names.insert(tool.name.as_str()),
                "duplicate tool {}",
                tool.name
            );
            ensure!(
                tool.parameters.is_object()
                    && tool.parameters.get("type").is_none_or(|s| s == "object"),
                "tool parameters must describe an object"
            );
        }
        match &self.tool_choice {
            ToolChoice::Named(name) => {
                ensure!(names.contains(name.as_str()), "unknown tool {name}")
            }
            ToolChoice::Required => ensure!(!self.tools.is_empty(), "tool_choice requires tools"),
            _ => {}
        }
        match &self.input {
            Input::Text(s) => ensure!(!s.is_empty(), "empty prompt"),
            Input::Tokens(ids) => ensure!(!ids.is_empty(), "empty token list"),
            Input::Chat(messages) => {
                ensure!(!messages.is_empty(), "empty conversation");
                for message in messages {
                    ensure!(!message.parts.is_empty(), "empty message");
                    for part in &message.parts {
                        match part {
                            Part::Media(media) => ensure!(
                                message.role == Role::User && !media.data.is_empty(),
                                "expected nonempty media in a user message"
                            ),
                            Part::ToolCall(call) => ensure!(
                                message.role == Role::Assistant
                                    && !call.name.is_empty()
                                    && !call.id.is_empty()
                                    && call.arguments.is_object(),
                                "invalid assistant tool call"
                            ),
                            Part::ToolResult { id, .. } => ensure!(
                                matches!(message.role, Role::Tool | Role::User) && !id.is_empty(),
                                "invalid tool result"
                            ),
                            Part::Reasoning(_) => ensure!(
                                message.role == Role::Assistant,
                                "only assistant messages can include reasoning"
                            ),
                            Part::Text(_) => {}
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn input_validation() {
        let mut r = Request::user("hi");
        r.sampling.temperature = f32::NAN;
        assert!(r.validate().is_err());
        r.sampling = Sampling::default();
        r.tool_choice = ToolChoice::Named("search".into());
        assert!(r.validate().is_err());
        r.tools.push(Tool {
            name: "search".into(),
            strict: false,
            description: String::new(),
            parameters: object_schema(),
        });
        r.validate().unwrap();
        r.json_schema = Some(object_schema());
        assert!(r.validate().is_err());
        r.tool_choice = ToolChoice::None;
        r.validate().unwrap();
        r.stop.push("}".into());
        assert!(r.validate().is_err());
    }
}

mod family;
pub use family::Family;
