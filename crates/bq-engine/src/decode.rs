//! Lossless streaming across partial UTF-8 pieces, reasoning frames, and stop
//! strings split across verified batches. Never turn a rejected draft into text.
use crate::{Event, Family, FinishReason, Input, Request};
use anyhow::{ensure, Result};
use bq_sampling::{Answer, Constraint};
use bq_tokenizer::Codec;

#[derive(Default)]
struct Utf8(Vec<u8>);
impl Utf8 {
    fn push(&mut self, b: &[u8], end: bool) -> String {
        self.0.extend_from_slice(b);
        let mut n = 0;
        let mut s = String::new();
        while n < self.0.len() {
            match std::str::from_utf8(&self.0[n..]) {
                Ok(t) => {
                    s.push_str(t);
                    n = self.0.len();
                }
                Err(e) => {
                    let prefix = n + e.valid_up_to();
                    s.push_str(std::str::from_utf8(&self.0[n..prefix]).unwrap());
                    n = prefix;
                    match e.error_len() {
                        Some(k) => {
                            s.push(char::REPLACEMENT_CHARACTER);
                            n += k;
                        }
                        None if end => {
                            s.push(char::REPLACEMENT_CHARACTER);
                            n = self.0.len();
                        }
                        None => break,
                    }
                }
            }
        }
        self.0.drain(..n);
        s
    }
}

#[derive(Default)]
struct Stop {
    patterns: Vec<String>,
    pending: Vec<u8>,
    found: Option<String>,
    utf8: Utf8,
}
impl Stop {
    fn push(&mut self, b: &[u8], end: bool) -> String {
        if self.found.is_some() {
            return String::new();
        }
        if self.patterns.is_empty() {
            return self.utf8.push(b, end);
        }
        self.pending.extend_from_slice(b);
        let mut limit = self.pending.len();
        let mut keep = 0;
        for pattern in &self.patterns {
            let p = pattern.as_bytes();
            if let Some(i) = self.pending.windows(p.len()).position(|v| v == p) {
                if i < limit {
                    limit = i;
                    self.found = Some(pattern.clone());
                }
            } else if !end {
                let max = p.len().saturating_sub(1).min(self.pending.len());
                let n = (1..=max)
                    .rev()
                    .find(|&n| self.pending.ends_with(&p[..n]))
                    .unwrap_or(0);
                keep = keep.max(n);
            }
        }
        let n = if self.found.is_some() {
            limit
        } else {
            limit - keep
        };
        let text = self
            .utf8
            .push(&self.pending[..n], end || self.found.is_some());
        self.pending.drain(..n);
        if self.found.is_some() {
            self.pending.clear();
        }
        text
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Channel {
    Text,
    Think,
    Header,
    Between,
}

struct Frames {
    family: Family,
    channel: Channel,
    header: Vec<u8>,
    chat: bool,
}
impl Frames {
    fn push(&mut self, bytes: &[u8]) -> Result<Option<Channel>> {
        if !self.chat {
            return Ok(Some(Channel::Text));
        }
        let next = match self.family {
            Family::Inkling => match bytes {
                b"<|message_model|>" => {
                    self.header.clear();
                    Some(Channel::Header)
                }
                b"<|content_thinking|>" => Some(Channel::Think),
                b"<|content_text|>"
                | b"<|content_tool_error|>"
                | b"<|content_invoke_tool_text|>" => Some(Channel::Text),
                b"<|end_message|>" => Some(Channel::Between),
                _ => None,
            },
            Family::Muse => match bytes {
                b"<|start|>" => {
                    self.header.clear();
                    Some(Channel::Header)
                }
                b"<|eom|>" => Some(Channel::Between),
                b"<|message|>" => {
                    let name = std::str::from_utf8(&self.header)?;
                    Some(if name.ends_with("to=self") {
                        Channel::Think
                    } else {
                        Channel::Text
                    })
                }
                _ => None,
            },
            Family::Nemo => match bytes {
                b"[THINK]" => Some(Channel::Think),
                b"[/THINK]" => Some(Channel::Text),
                _ => None,
            },
            _ => match bytes {
                b"<think>" => Some(Channel::Think),
                b"</think>" => Some(Channel::Text),
                _ => None,
            },
        };
        if let Some(c) = next {
            self.channel = c;
            return Ok(None);
        }
        if self.channel == Channel::Header {
            self.header.extend_from_slice(bytes);
            ensure!(self.header.len() <= 4096, "unterminated response header");
            return Ok(None);
        }
        if self.channel == Channel::Between {
            return Ok(None);
        }
        Ok(Some(self.channel))
    }
}

pub(crate) struct Decoder {
    pub constraint: Option<Constraint>,
    frames: Frames,
    stop: Stop,
    stop_ids: Vec<u32>,
    thinking: Stop,
    json: String,
    pub tokens: u32,
    pub reasoning_tokens: u32,
    pub matched: bool,
}

impl Decoder {
    pub fn new(
        r: &Request,
        family: Family,
        thinking: bool,
        constraint: Option<Constraint>,
    ) -> Self {
        let chat = matches!(r.input, Input::Chat(_)) && constraint.is_none();
        let channel = if thinking {
            Channel::Think
        } else if chat && family == Family::Muse {
            Channel::Header
        } else {
            Channel::Text
        };
        Self {
            frames: Frames {
                family,
                channel,
                header: vec![],
                chat,
            },
            stop: Stop {
                patterns: r.stop.clone(),
                ..Default::default()
            },
            stop_ids: r.stop_token_ids.clone(),
            thinking: Stop {
                patterns: r.stop.clone(),
                ..Default::default()
            },
            json: String::new(),
            tokens: 0,
            reasoning_tokens: 0,
            matched: false,
            constraint,
        }
    }
    pub fn tokens(&mut self, ids: &[u32], codec: &Codec) -> Result<Vec<Event>> {
        let mut events = Vec::new();
        if self.matched || ids.is_empty() {
            return Ok(events);
        }
        let mut confirmed = Vec::new();
        let mut text = String::new();
        let mut reasoning = String::new();
        for &id in ids {
            self.tokens += 1;
            confirmed.push(id);
            if codec.is_stop(id) {
                break;
            }
            if self.stop_ids.contains(&id) {
                self.matched = true;
                break;
            }
            if let Some(c) = &mut self.constraint {
                c.commit(&[id])?;
            }
            let bytes = codec.piece(id)?;
            let previous = self.frames.channel;
            let channel = self.frames.push(bytes)?;
            // A single accepted batch may end one message and begin another.
            // Finish the previous channel before emitting the next, even if a
            // stop prefix is still buffered when its frame closes.
            if previous != self.frames.channel && matches!(previous, Channel::Text | Channel::Think)
            {
                text += &self.stop.push(&[], true);
                reasoning += &self.thinking.push(&[], true);
                events.push(Event::Delta {
                    ids: std::mem::take(&mut confirmed),
                    text: std::mem::take(&mut text),
                    reasoning: std::mem::take(&mut reasoning),
                });
            }
            match channel {
                Some(Channel::Think) => {
                    self.reasoning_tokens += 1;
                    reasoning += &self.thinking.push(bytes, false);
                }
                Some(Channel::Text) => {
                    text += &self.stop.push(bytes, false);
                }
                _ => {}
            }
            if self.stop.found.is_some() || self.thinking.found.is_some() {
                self.matched = true;
                break;
            }
        }
        if let Some(c) = &self.constraint {
            self.json += &text;
            if c.tools() {
                text.clear();
            }
        }
        if !confirmed.is_empty() || !text.is_empty() || !reasoning.is_empty() {
            events.push(Event::Delta {
                ids: confirmed,
                text,
                reasoning,
            });
        }
        Ok(events)
    }

    pub fn finish(
        &mut self,
        id: u64,
        reason: &mut FinishReason,
    ) -> Result<(Vec<Event>, Option<String>)> {
        let mut events = vec![];
        let mut text = self.stop.push(&[], true);
        let reasoning = self.thinking.push(&[], true);
        if *reason != FinishReason::Cancelled && self.matched {
            *reason = FinishReason::Stop;
        }
        if let Some(matcher) = &mut self.constraint {
            self.json += &text;
            if matcher.tools() {
                text.clear();
            }
            if *reason != FinishReason::Cancelled {
                match matcher.finish(id, &self.json) {
                    Ok(Answer::Json) => {}
                    Ok(Answer::Text(value)) => text = value,
                    Ok(Answer::Call(call)) => {
                        *reason = FinishReason::ToolCalls;
                        events.push(Event::ToolCall { call });
                    }
                    // A hard token limit may cut a value. No partial call is executable.
                    Err(_) if *reason == FinishReason::Length => {}
                    Err(e) => return Err(e),
                }
            }
        }
        if !text.is_empty() || !reasoning.is_empty() {
            events.push(Event::Delta {
                ids: vec![],
                text,
                reasoning,
            });
        }
        Ok((
            events,
            self.stop
                .found
                .take()
                .or_else(|| self.thinking.found.take()),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unicode_stops_never_leak_partial_prefixes() {
        let mut stop = Stop {
            patterns: vec!["停止".into(), "END".into()],
            ..Default::default()
        };
        let s = "你好停止 more".as_bytes();
        assert_eq!(stop.push(&s[..2], false), "");
        assert_eq!(stop.push(&s[2..10], false), "你好");
        assert_eq!(stop.push(&s[10..], false), "");
        assert_eq!(stop.found.as_deref(), Some("停止"));
        let mut other = Stop {
            patterns: vec!["end".into()],
            ..Default::default()
        };
        assert_eq!(other.push(b"open", false), "op");
        assert_eq!(other.push(b"", true), "en");
        let mut utf8 = Utf8::default();
        assert_eq!(utf8.push(&[0xff, b'x', 0xc3], false), "�x");
        assert_eq!(utf8.push(&[0xa9], true), "é");
    }
    #[test]
    fn separates_returning_reasoning_frames() {
        let mut frames = Frames {
            family: Family::Muse,
            channel: Channel::Header,
            chat: true,
            header: vec![],
        };
        for tag in [" to", "=self", "<|message|>"] {
            assert!(frames.push(tag.as_bytes()).unwrap().is_none());
        }
        assert_eq!(frames.push(b"why").unwrap(), Some(Channel::Think));
        for tag in ["<|eom|>", "<|start|>", "assistant to=user", "<|message|>"] {
            assert!(frames.push(tag.as_bytes()).unwrap().is_none());
        }
        assert_eq!(frames.push(b"yes").unwrap(), Some(Channel::Text));
    }
}
