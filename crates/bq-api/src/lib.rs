//! Local request and event adapters. The host supplies JSON, chooses a model,
//! resolves history and owns any HTTP, SSE, authentication or tool execution.
use anyhow::{bail, Result};
use bq_core::{Request, Response};
use serde_json::Value;
use std::{
    str::FromStr,
    time::{SystemTime, UNIX_EPOCH},
};

mod defaults;
pub use defaults::{effort, Defaults, StrictThinking};
mod input;
mod output;
mod stream;
pub use stream::Encoder;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protocol {
    Chat,
    Responses,
    Messages,
}
impl Protocol {
    /// Encode a reply after the host has moved the request into the engine.
    pub fn response(self, response: &Response, model: &str) -> Value {
        output::response(self, response, model, now())
    }
}
impl FromStr for Protocol {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "chat" | "chat.completions" | "/v1/chat/completions" => Ok(Self::Chat),
            "responses" | "/v1/responses" => Ok(Self::Responses),
            "messages" | "anthropic" | "/v1/messages" => Ok(Self::Messages),
            _ => bail!("expected chat, responses or messages"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Call {
    pub protocol: Protocol,
    pub model: Option<String>,
    pub request: Request,
    pub stream: bool,
    pub include_usage: bool,
}
impl Call {
    pub fn parse(protocol: Protocol, body: &Value) -> Result<Self> {
        Self::parse_with(protocol, body, &Defaults::default())
    }
    pub fn parse_with(protocol: Protocol, body: &Value, defaults: &Defaults) -> Result<Self> {
        input::parse(protocol, body, defaults)
    }
    pub fn response(&self, response: &Response, model: &str) -> Value {
        self.protocol.response(response, model)
    }
    pub fn encoder(&self, model: &str) -> Encoder {
        Encoder::new(self.protocol, model, self.include_usage)
    }
}
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests;
