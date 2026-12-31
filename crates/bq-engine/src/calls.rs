// SPDX-License-Identifier: Apache-2.0
// Model call layouts follow Splash 1.9.3 server/chat_format.py and server/output.py.
//! Decode completed tool frames. Only the marked argument bytes are held;
//! reasoning and answer text are delivered independently by the decoder.
mod stream;
mod value;
use crate::{Family, Request, Tool, ToolCall, ToolChoice};
use anyhow::{ensure, Context, Result};
use serde_json::{Map, Value};
use value::Types;

pub(crate) struct Calls {
    tools: Vec<Tool>,
    choice: ToolChoice,
    parallel: bool,
    pub count: usize,
    bytes: Vec<u8>,
    preview: stream::Preview,
}

// Prefer exact matches. Never guess between two declared tools and
// never promote a name that the client did not offer.
fn resolve(tools: &[Tool], name: &str) -> Option<usize> {
    if let Some(i) = tools.iter().position(|t| t.name == name) {
        return Some(i);
    }
    let mut matches = tools
        .iter()
        .enumerate()
        .filter(|(_, t)| t.name.eq_ignore_ascii_case(name));
    let (index, _) = matches.next()?;
    matches.next().is_none().then_some(index)
}

impl Calls {
    pub fn new(r: &Request) -> Self {
        Self {
            tools: r.tools.clone(),
            choice: r.tool_choice.clone(),
            parallel: r.parallel_tool_calls,
            count: 0,
            bytes: vec![],
            preview: Default::default(),
        }
    }

    pub fn required(&self) -> bool {
        matches!(self.choice, ToolChoice::Required | ToolChoice::Named(_))
    }

    pub fn complete(&mut self, id: u64, family: Family, header: &[u8]) -> Result<ToolCall> {
        ensure!(self.choice != ToolChoice::None, "unexpected tool call");
        ensure!(
            self.count == 0 || (self.parallel && !matches!(self.choice, ToolChoice::Named(_))),
            "unexpected parallel call"
        );
        let body = std::mem::take(&mut self.bytes);
        let raw = std::str::from_utf8(&body)?.trim();
        let header = std::str::from_utf8(header)?.trim();
        let (name, body) = match family {
            Family::Inkling => (header, raw),
            Family::Nemo => raw.split_once("[ARGS]").context("missing tool arguments")?,
            Family::Flint => raw.split_at(raw.find("<arg_key>").unwrap_or(raw.len())),
            Family::Muse => {
                let raw = raw
                    .strip_prefix("<atem:function_calls>")
                    .context("missing tool block")?
                    .trim();
                let (name, rest) = raw
                    .strip_prefix("<atem:invoke name=\"")
                    .and_then(|s| s.split_once("\">"))
                    .context("missing tool name")?;
                ensure!(
                    header.rsplit_once("to=").is_some_and(|(_, n)| n == name),
                    "conflicting tool names"
                );
                (
                    name,
                    rest.trim()
                        .strip_suffix("</atem:function_calls>")
                        .context("missing tool block close")?
                        .trim()
                        .strip_suffix("</atem:invoke>")
                        .context("missing invoke close")?,
                )
            }
            _ => {
                let (name, rest) = raw
                    .strip_prefix("<function=")
                    .and_then(|s| s.split_once('>'))
                    .context("missing function tag")?;
                (
                    name,
                    rest.trim()
                        .strip_suffix("</function>")
                        .context("missing function close")?,
                )
            }
        };
        let mut object = if family == Family::Inkling {
            serde_json::from_str(body)?
        } else {
            Value::Null
        };
        let name = if family == Family::Inkling && name.trim().is_empty() {
            object["name"].as_str().context("missing tool name")?.trim()
        } else {
            name.trim()
        };
        let index = resolve(&self.tools, name).context("model requested an undeclared tool")?;
        let tool = &self.tools[index];
        ensure!(
            !matches!(&self.choice,ToolChoice::Named(n) if n!=&tool.name),
            "unexpected named tool"
        );
        let arguments = match family {
            Family::Inkling => {
                if let Some(written) = object.get("name") {
                    ensure!(
                        written
                            .as_str()
                            .and_then(|n| resolve(&self.tools, n.trim()))
                            == Some(index),
                        "conflicting tool names"
                    );
                }
                if object.get("args").is_some() || object.get("name").is_some() {
                    object["args"].take()
                } else {
                    object
                }
            }
            Family::Nemo => serde_json::from_str(body)?,
            _ => parse_tags(family, tool, body)?,
        };
        bq_sampling::validate_arguments(tool, &arguments)?;
        let call = ToolCall {
            id: format!("call_{id}_{}", self.count),
            name: tool.name.clone(),
            arguments,
        };
        self.count += 1;
        Ok(call)
    }
}

fn tags(family: Family) -> (&'static str, &'static str, &'static str) {
    match family {
        Family::Flint => ("<arg_key>", "</arg_key><arg_value>", "</arg_value>"),
        Family::Muse => ("<atem:parameter name=\"", "\">", "</atem:parameter>"),
        _ => ("<parameter=", ">", "</parameter>"),
    }
}

fn parse_tags(family: Family, tool: &Tool, mut body: &str) -> Result<Value> {
    let (open, mid, close) = tags(family);
    let mut args = Map::new();
    while !body.trim().is_empty() {
        let (name, tail) = body
            .trim_start()
            .strip_prefix(open)
            .and_then(|s| s.split_once(mid))
            .context("invalid tool parameter")?;
        let (value, tail) = tail
            .split_once(close)
            .context("incomplete tool parameter")?;
        let name = name.trim();
        if !name.is_empty() && !args.contains_key(name) {
            let value = value.strip_prefix('\n').unwrap_or(value);
            let value = value.strip_suffix('\n').unwrap_or(value);
            args.insert(name.into(), Types::parameter(tool, name).convert(value));
        }
        body = tail;
    }
    Ok(Value::Object(args))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn tool_calls_reject_mismatched_names_and_obey_limits() {
        let mut r = Request::user("hi");
        r.tools.push(Tool {
            name: "lookup".into(), description: String::new(), strict: true,
            parameters:json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})
        });
        r.parallel_tool_calls = false;
        let mut calls = Calls::new(&r);
        let valid = br#"{"name":"lookup","args":{"city":"Tokyo"}}"#;
        for (header, raw) in [
            ("other", valid.as_slice()),
            ("lookup", br#"{"name":"other","args":{}}"#),
            ("lookup", br#"{"name":"lookup","args":{"city":123}}"#),
            ("lookup", br#"{"name":"lookup","args":"wrong"}"#),
        ] {
            calls.bytes = raw.to_vec();
            assert!(calls
                .complete(1, Family::Inkling, header.as_bytes())
                .is_err());
        }
        assert_eq!(calls.count, 0);
        calls.bytes = valid.to_vec();
        assert!(calls.complete(1, Family::Inkling, b"lookup").is_ok());
        calls.bytes = valid.to_vec();
        assert!(calls.complete(1, Family::Inkling, b"lookup").is_err());
    }
}
