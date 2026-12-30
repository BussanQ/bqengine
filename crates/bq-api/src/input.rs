use super::{Call, Protocol};
use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::{
    engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD},
    Engine,
};
use bq_core::{
    Input, Media, MediaKind, Message, Part, Priority, ReasoningEffort, Request, Role, Tool,
    ToolCall, ToolChoice,
};
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use std::{collections::HashSet, time::Duration};

fn opt<T: DeserializeOwned>(v: &Value, key: &str) -> Result<Option<T>> {
    v.get(key)
        .filter(|s| !s.is_null())
        .map(|s| serde_json::from_value(s.clone()).with_context(|| format!("invalid {key}")))
        .transpose()
}
fn required<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    v.get(k)
        .and_then(Value::as_str)
        .with_context(|| format!("expected string {k}"))
}
fn array<'a>(v: &'a Value, k: &str) -> Result<&'a [Value]> {
    v.get(k)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .with_context(|| format!("expected array {k}"))
}
fn object(v: &Value) -> Result<()> {
    ensure!(v.is_object(), "expected a JSON object");
    Ok(())
}

fn attachment(encoded: &str, kind: MediaKind) -> Result<Part> {
    let (data, mime) = if let Some(url) = encoded.strip_prefix("data:") {
        let (header, data) = url.split_once(',').context("malformed data URL")?;
        let (mime, encoding) = header.split_once(';').context("media must use base64")?;
        ensure!(
            encoding.split(';').any(|s| s == "base64"),
            "media must use base64"
        );
        (data, Some(mime))
    } else {
        ensure!(
            kind == MediaKind::Pdf && !encoded.contains(':'),
            "media must be inline base64, resolve external URLs in the host"
        );
        (encoded, None)
    };
    if let Some(mime) = mime {
        let allowed = match kind {
            MediaKind::Image => matches!(
                mime,
                "image/png" | "image/jpeg" | "image/jpg" | "image/gif" | "image/webp"
            ),
            MediaKind::Pdf => mime == "application/pdf",
            MediaKind::Video => matches!(mime, "video/mp4" | "video/quicktime"),
        };
        ensure!(allowed, "unexpected media type {mime}");
    }
    let max = if kind == MediaKind::Image {
        32 << 20
    } else {
        64 << 20
    };
    ensure!(data.len() <= max * 3 / 2, "encoded media too large");
    let s = data
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect::<Vec<_>>();
    let engine = match (s.contains(&b'-') || s.contains(&b'_'), s.len() % 4) {
        (false, 0) => STANDARD,
        (false, _) => STANDARD_NO_PAD,
        (true, 0) => URL_SAFE,
        (true, _) => URL_SAFE_NO_PAD,
    };
    let data = engine.decode(s).context("invalid media base64")?;
    ensure!(
        !data.is_empty() && data.len() <= max,
        "empty or excessive media payload"
    );
    Ok(Part::Media(Media {
        kind,
        data: data.into(),
    }))
}

fn block_media(part: &Value, kind: MediaKind) -> Result<Part> {
    let source = &part["source"];
    ensure!(
        required(source, "type")? == "base64",
        "only inline base64 content is supported"
    );
    let mime = required(source, "media_type")?;
    ensure!(mime.len() <= 64, "invalid MIME type");
    let data = required(source, "data")?;
    ensure!(data.len() <= 96 << 20, "encoded media too large");
    attachment(&format!("data:{mime};base64,{data}"), kind)
}
fn text_content(v: &Value) -> Result<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Array(items) => items
            .iter()
            .map(|item| {
                ensure!(
                    matches!(
                        required(item, "type")?,
                        "text" | "input_text" | "output_text" | "summary_text" | "reasoning_text"
                    ),
                    "expected text blocks"
                );
                Ok(required(item, "text")?.to_string())
            })
            .collect::<Result<Vec<_>>>()
            .map(|s| s.join("")),
        _ => bail!("expected text or an array of text blocks"),
    }
}
fn arguments(v: &Value) -> Result<Value> {
    let args = match v {
        Value::String(s) if s.trim().is_empty() => json!({}),
        Value::String(s) => serde_json::from_str(s).context("malformed tool arguments")?,
        Value::Object(_) => v.clone(),
        _ => bail!("expected tool argument object"),
    };
    object(&args)?;
    Ok(args)
}
fn tool_call(id: &str, f: &Value, key: &str) -> Result<Part> {
    Ok(Part::ToolCall(ToolCall {
        id: id.into(),
        name: required(f, "name")?.into(),
        arguments: arguments(&f[key])?,
    }))
}
fn part(block: &Value) -> Result<Vec<Part>> {
    let kind = required(block, "type")?;
    let value = match kind {
        "text" | "input_text" | "output_text" => Part::Text(required(block, "text")?.into()),
        "thinking" => Part::Reasoning(required(block, "thinking")?.into()),
        "reasoning_text" | "summary_text" => Part::Reasoning(required(block, "text")?.into()),
        "image_url" | "input_image" | "input_video" | "video_url" | "video" => {
            let (field, k) = if matches!(kind, "image_url" | "input_image") {
                ("image_url", MediaKind::Image)
            } else if kind == "video" {
                ("video", MediaKind::Video)
            } else {
                ("video_url", MediaKind::Video)
            };
            let url = &block[field];
            attachment(
                url.as_str()
                    .or_else(|| url.get("url")?.as_str())
                    .context("missing media data URL")?,
                k,
            )?
        }
        "file" | "input_file" => {
            let src = if kind == "file" {
                &block["file"]
            } else {
                block
            };
            attachment(required(src, "file_data")?, MediaKind::Pdf)?
        }
        "image" => block_media(block, MediaKind::Image)?,
        "document" => {
            let mut parts = Vec::new();
            for field in ["title", "context"] {
                if let Some(value) = opt::<String>(block, field)? {
                    parts.push(Part::Text(format!("{value}\n")));
                }
            }
            if block["source"]["type"] == "text" {
                parts.push(Part::Text(required(&block["source"], "data")?.into()));
            } else {
                parts.push(block_media(block, MediaKind::Pdf)?);
            }
            return Ok(parts);
        }
        "tool_use" => tool_call(required(block, "id")?, block, "input")?,
        "tool_result" => Part::ToolResult {
            id: required(block, "tool_use_id")?.into(),
            content: text_content(&block["content"])?,
            is_error: opt(block, "is_error")?.unwrap_or(false),
        },
        _ => bail!("unsupported content part {kind}"),
    };
    Ok(vec![value])
}

fn message(v: &Value) -> Result<Message> {
    let role: Role = opt(v, "role")?.context("message role required")?;
    if role == Role::Tool {
        return Ok(Message {
            role,
            parts: vec![Part::ToolResult {
                id: required(v, "tool_call_id")?.into(),
                content: text_content(&v["content"])?,
                is_error: false,
            }],
        });
    }
    let mut parts = Vec::new();
    if let Some(s) = opt::<String>(v, "reasoning_content")?.or(opt(v, "reasoning")?) {
        parts.push(Part::Reasoning(s));
    }
    match &v["content"] {
        Value::Null if role == Role::Assistant => {}
        Value::String(text) => parts.push(Part::Text(text.clone())),
        Value::Array(a) => {
            for b in a {
                parts.extend(part(b)?);
            }
        }
        _ => bail!("invalid message content"),
    }
    if !v["tool_calls"].is_null() {
        for call in array(v, "tool_calls")? {
            ensure!(
                call["type"] == "function",
                "only function tool calls are supported"
            );
            parts.push(tool_call(
                required(call, "id")?,
                &call["function"],
                "arguments",
            )?);
        }
    }
    Ok(Message { role, parts })
}

fn conversation(p: Protocol, v: &Value) -> Result<Input> {
    let mut messages = vec![];
    if p == Protocol::Responses {
        ensure!(
            v["previous_response_id"].is_null(),
            "pass previous response items in input, the host owns response history"
        );
        if let Some(s) = opt::<String>(v, "instructions")? {
            messages.push(Message::system(s));
        }
        if let Some(s) = v["input"].as_str() {
            messages.push(Message::user(s));
        } else {
            let mut reasoning = String::new();
            for item in array(v, "input")? {
                let mut msg = match item["type"].as_str().unwrap_or("message") {
                    "message" => message(item)?,
                    "function_call" => Message {
                        role: Role::Assistant,
                        parts: vec![tool_call(required(item, "call_id")?, item, "arguments")?],
                    },
                    "function_call_output" => Message {
                        role: Role::Tool,
                        parts: vec![Part::ToolResult {
                            id: required(item, "call_id")?.into(),
                            content: text_content(&item["output"])?,
                            is_error: false,
                        }],
                    },
                    "reasoning" => {
                        let content = if !item["content"].is_null() {
                            &item["content"]
                        } else {
                            &item["summary"]
                        };
                        reasoning += &text_content(content)?;
                        continue;
                    }
                    "input_text" | "input_image" | "input_video" | "input_file" => Message {
                        role: Role::User,
                        parts: part(item)?,
                    },
                    other => bail!("unsupported Responses input item {other}"),
                };
                if !reasoning.is_empty() {
                    ensure!(
                        msg.role == Role::Assistant,
                        "reasoning must precede assistant output"
                    );
                    msg.parts
                        .insert(0, Part::Reasoning(std::mem::take(&mut reasoning)));
                }
                messages.push(msg);
            }
            ensure!(
                reasoning.is_empty(),
                "reasoning item lacks assistant output"
            );
        }
    } else {
        if p == Protocol::Messages && !v["system"].is_null() {
            messages.push(Message::system(text_content(&v["system"])?));
        }
        for msg in array(v, "messages")? {
            messages.push(message(msg)?);
        }
    }
    ensure!(
        messages.iter().any(|m| m.role == Role::User),
        "conversation requires a user turn"
    );
    Ok(Input::Chat(messages))
}
fn tools(p: Protocol, v: &Value) -> Result<Vec<Tool>> {
    if v["tools"].is_null() {
        return Ok(vec![]);
    }
    let mut result = vec![];
    for t in array(v, "tools")? {
        let (f, k) = match p {
            Protocol::Chat => {
                ensure!(
                    t["type"] == "function",
                    "only local function tools are supported"
                );
                (&t["function"], "parameters")
            }
            Protocol::Responses => {
                ensure!(t["type"] == "function", "only function tools are supported");
                (t, "parameters")
            }
            Protocol::Messages => {
                ensure!(
                    t["type"].is_null() || t["type"] == "custom",
                    "only custom tools are supported"
                );
                (t, "input_schema")
            }
        };
        result.push(Tool {
            name: required(f, "name")?.into(),
            description: opt(f, "description")?.unwrap_or_default(),
            parameters: f
                .get(k)
                .cloned()
                .unwrap_or_else(|| json!({"type":"object"})),
        });
    }
    Ok(result)
}

fn choice(v: &Value) -> Result<ToolChoice> {
    let c = &v["tool_choice"];
    if c.is_null() {
        return Ok(ToolChoice::Auto);
    }
    let kind = if let Some(k) = c.as_str() {
        k
    } else {
        required(c, "type")?
    };
    Ok(match kind {
        "auto" => ToolChoice::Auto,
        "none" => ToolChoice::None,
        "required" | "any" => ToolChoice::Required,
        "tool" | "function" => ToolChoice::Named(
            required(
                if c["function"].is_object() {
                    &c["function"]
                } else {
                    c
                },
                "name",
            )?
            .into(),
        ),
        _ => bail!("unsupported tool_choice"),
    })
}

fn schema(p: Protocol, v: &Value) -> Result<Option<Value>> {
    let format = match p {
        Protocol::Chat => &v["response_format"],
        Protocol::Responses => &v["text"]["format"],
        Protocol::Messages => v
            .pointer("/output_config/format")
            .or_else(|| v.get("output_format"))
            .unwrap_or(&Value::Null),
    };
    if format.is_null() {
        return Ok(None);
    }
    Ok(match required(format, "type")? {
        "text" => None,
        "json_object" => Some(json!({"type":"object"})),
        "json_schema" => {
            let obj = if p == Protocol::Chat {
                &format["json_schema"]
            } else {
                format
            };
            Some(obj.get("schema").context("schema is required")?.clone())
        }
        _ => bail!("unsupported output format"),
    })
}

fn reasoning(p: Protocol, v: &Value, r: &mut Request) -> Result<()> {
    let fields = match p {
        Protocol::Chat => vec![
            v.get("reasoning_effort"),
            v.pointer("/chat_template_kwargs/reasoning_effort"),
        ],
        Protocol::Responses => vec![v.pointer("/reasoning/effort")],
        Protocol::Messages => vec![v.pointer("/output_config/effort")],
    };
    for value in fields.into_iter().flatten().filter(|v| !v.is_null()) {
        let effort = if value == "off" {
            ReasoningEffort::None
        } else {
            serde_json::from_value(value.clone()).context("invalid reasoning effort")?
        };
        ensure!(
            r.reasoning_effort.is_none_or(|existing| existing == effort),
            "conflicting reasoning effort"
        );
        r.reasoning_effort = Some(effort);
    }
    r.thinking_budget = match opt::<i64>(v, "thinking_token_budget")? {
        Some(-1) | None => None,
        Some(v) => Some(v.try_into().context("invalid thinking_token_budget")?),
    };
    if p == Protocol::Messages && !v["thinking"].is_null() {
        match required(&v["thinking"], "type")? {
            "disabled" => r.reasoning_effort = Some(ReasoningEffort::None),
            "enabled" => {
                r.thinking_budget = Some(
                    opt(&v["thinking"], "budget_tokens")?
                        .context("thinking requires budget_tokens")?,
                );
                r.reasoning_effort.get_or_insert(ReasoningEffort::High);
            }
            "adaptive" => {
                r.reasoning_effort.get_or_insert(ReasoningEffort::High);
            }
            _ => bail!("unknown thinking mode"),
        }
    }
    if let Some(enable) =
        opt::<bool>(&v["chat_template_kwargs"], "enable_thinking")?.or(opt(v, "enable_thinking")?)
    {
        ensure!(
            r.reasoning_effort
                .is_none_or(|x| (x != ReasoningEffort::None) == enable),
            "thinking and reasoning_effort conflict"
        );
        r.reasoning_effort.get_or_insert(if enable {
            ReasoningEffort::High
        } else {
            ReasoningEffort::None
        });
    }
    Ok(())
}

pub(super) fn parse(protocol: Protocol, v: &Value) -> Result<Call> {
    object(v)?;
    ensure!(
        opt::<usize>(v, "n")?.unwrap_or(1) == 1,
        "one result per request is supported"
    );
    for field in [
        "logit_bias",
        "audio",
        "prediction",
        "suffix",
        "parallel_tool_calls",
        "logprobs",
        "top_logprobs",
    ] {
        let x = &v[field];
        ensure!(
            x.is_null() || x == false,
            "unsupported request field {field}"
        );
    }
    let model = opt::<String>(v, "model")?;
    let stream = opt(v, "stream")?.unwrap_or(false);
    let include_usage = opt(&v["stream_options"], "include_usage")?.unwrap_or(false);
    let mut r = Request::new(conversation(protocol, v)?);
    let fields = match protocol {
        Protocol::Chat => &["max_completion_tokens", "max_tokens"][..],
        Protocol::Responses => &["max_output_tokens"][..],
        Protocol::Messages => &["max_tokens"][..],
    };
    let mut limits = HashSet::new();
    for &k in fields {
        if let Some(v) = opt::<u32>(v, k)? {
            limits.insert(v);
        }
    }
    ensure!(limits.len() <= 1, "conflicting output token limits");
    ensure!(
        protocol != Protocol::Messages || !limits.is_empty(),
        "max_tokens is required"
    );
    if let Some(n) = limits.into_iter().next() {
        r.max_tokens = n;
    }
    macro_rules! field {
        ($k:ident) => {
            if let Some(x) = opt(v, stringify!($k))? {
                r.sampling.$k = x;
            }
        };
    }
    field!(temperature);
    field!(top_p);
    field!(top_k);
    field!(min_p);
    field!(seed);
    field!(presence_penalty);
    field!(frequency_penalty);
    field!(repetition_penalty);
    r.tools = tools(protocol, v)?;
    r.tool_choice = choice(v)?;
    r.json_schema = schema(protocol, v)?;
    r.cache_salt = opt(v, "cache_salt")?.unwrap_or_default();
    r.report_progress = opt(v, "return_progress")?.unwrap_or(false);
    r.ignore_eos = opt(v, "ignore_eos")?.unwrap_or(false);
    r.priority = opt::<Priority>(v, "priority")?.unwrap_or_default();
    r.timeout = opt::<u64>(v, "timeout_ms")?.map(Duration::from_millis);
    r.stop_token_ids = opt(v, "stop_token_ids")?.unwrap_or_default();
    let stop = &v[if protocol == Protocol::Messages {
        "stop_sequences"
    } else {
        "stop"
    }];
    r.stop = match stop {
        Value::Null => vec![],
        Value::String(s) => vec![s.clone()],
        Value::Array(_) => serde_json::from_value(stop.clone())?,
        _ => return Err(anyhow!("expected stop string or list")),
    };
    reasoning(protocol, v, &mut r)?;
    r.validate()?;
    Ok(Call {
        protocol,
        model,
        request: r,
        stream,
        include_usage,
    })
}
