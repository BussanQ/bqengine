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
        Value::Null if matches!(role, Role::System | Role::Developer) && v["tools"].is_array() => {
            parts.push(Part::Text(String::new()))
        }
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
fn tools(p: Protocol, v: &Value, r: &mut Request) -> Result<()> {
    // Re-declaration across messages replaces the definition in its
    // original slot. A duplicate inside a single list is an input error.
    let mut declarations = vec![(None, v)];
    if p == Protocol::Chat {
        let mut leading = true;
        for (i, m) in array(v, "messages")?.iter().enumerate() {
            if matches!(m["role"].as_str(), Some("system" | "developer")) {
                if m.get("tools").is_some() {
                    declarations.push(((!leading).then_some(i), m));
                }
            } else {
                leading = false;
            }
        }
    }
    let mut slots = std::collections::HashMap::new();
    for (at, message) in declarations {
        if message["tools"].is_null() {
            continue;
        }
        let mut seen = HashSet::new();
        let mut raw = vec![];
        for t in array(message, "tools")? {
            object(t)?;
            let kind = if p == Protocol::Messages {
                "custom"
            } else {
                "function"
            };
            ensure!(
                t["type"].is_null() || t["type"] == kind,
                "only local function tools are supported"
            );
            let entry = if p == Protocol::Chat {
                if t["type"].is_null() {
                    let mut normalized = json!({"type":"function"});
                    for (key, value) in t.as_object().unwrap() {
                        if key != "type" {
                            normalized[key] = value.clone();
                        }
                    }
                    normalized
                } else {
                    t.clone()
                }
            } else {
                let mut function = json!({});
                for key in ["name", "description", "parameters", "strict"] {
                    let field = if p == Protocol::Messages && key == "parameters" {
                        "input_schema"
                    } else {
                        key
                    };
                    if let Some(value) = t.get(field) {
                        function[key] = value.clone();
                    } else if field == "input_schema" {
                        function[key] = json!({});
                    }
                }
                json!({"type":"function","function":function})
            };
            let function = &entry["function"];
            let name = required(function, "name")?.to_owned();
            ensure!(seen.insert(name.clone()), "duplicate tool {name}");
            let params = if function["parameters"].is_null() {
                json!({})
            } else {
                function["parameters"].clone()
            };
            ensure!(
                params.is_object(),
                "tool parameters must describe an object"
            );
            let tool = Tool {
                name: name.clone(),
                description: opt(function, "description")?.unwrap_or_default(),
                parameters: params,
                strict: opt(function, "strict")?.unwrap_or(false),
            };
            let i = *slots.entry(name).or_insert(r.tools.len());
            if i == r.tools.len() {
                r.tools.push(tool);
            } else {
                r.tools[i] = tool;
            }
            raw.push(entry);
        }
        if !raw.is_empty() {
            r.tool_declarations.push((at, raw));
        }
    }
    Ok(())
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
    if !v["chat_template_kwargs"].is_null() {
        r.chat_template_kwargs = v["chat_template_kwargs"]
            .as_object()
            .context("chat_template_kwargs must be an object")?
            .clone();
        for reserved in [
            "add_generation_prompt",
            "chat_template",
            "continue_final_message",
            "conversation",
            "documents",
            "messages",
            "return_dict",
            "tokenize",
            "tools",
        ] {
            ensure!(
                !r.chat_template_kwargs.contains_key(reserved),
                "chat_template_kwargs cannot set {reserved}"
            );
        }
        for field in ["reasoning_effort", "enable_thinking", "preserve_thinking"] {
            r.chat_template_kwargs.remove(field);
        }
    }
    let protocol_effort = match p {
        Protocol::Chat => opt::<String>(v, "reasoning_effort")?,
        Protocol::Responses => opt::<String>(&v["reasoning"], "effort")?,
        Protocol::Messages => opt::<String>(&v["output_config"], "effort")?,
    };
    if p == Protocol::Messages {
        ensure!(
            v["output_config"].is_null() || v["output_config"].is_object(),
            "output_config must be an object"
        );
        ensure!(
            protocol_effort
                .as_deref()
                .is_none_or(|effort| matches!(effort, "low" | "medium" | "high" | "xhigh" | "max")),
            "invalid output_config.effort"
        );
    }
    let template_effort = opt::<String>(&v["chat_template_kwargs"], "reasoning_effort")?;
    let parse = |value: Option<String>| value.as_deref().map(crate::effort).transpose();
    r.reasoning_effort = parse(template_effort)?.or(parse(protocol_effort)?);
    if p == Protocol::Messages && v["thinking"].is_null() {
        r.reasoning_effort = Some(ReasoningEffort::None);
    }
    r.thinking_budget = match opt::<i64>(v, "thinking_token_budget")? {
        Some(-1) | None => None,
        Some(v) => Some(v.try_into().context("invalid thinking_token_budget")?),
    };
    r.preserve_thinking = opt::<bool>(&v["chat_template_kwargs"], "preserve_thinking")?
        .or(opt(v, "preserve_thinking")?);
    if p == Protocol::Messages
        && v.pointer("/context_management/edits")
            .and_then(Value::as_array)
            .is_some_and(|edits| {
                edits
                    .iter()
                    .any(|e| e["type"] == "clear_thinking_20251015" && e["keep"] == "all")
            })
    {
        r.preserve_thinking = Some(true);
    }
    if p == Protocol::Messages && !v["thinking"].is_null() {
        if let Some(display) = opt::<String>(&v["thinking"], "display")? {
            ensure!(
                v["thinking"]["type"] != "disabled",
                "thinking.display requires thinking"
            );
            r.omit_thinking = match display.as_str() {
                "summarized" => false,
                "omitted" | "updates" => true,
                _ => bail!("invalid thinking.display"),
            };
        }
        match required(&v["thinking"], "type")? {
            "disabled" => r.reasoning_effort = Some(ReasoningEffort::None),
            "enabled" => {
                let budget = opt::<u32>(&v["thinking"], "budget_tokens")?
                    .context("thinking requires budget_tokens")?;
                ensure!(
                    budget >= 1024,
                    "thinking.budget_tokens must be at least 1024"
                );
                r.thinking_budget = Some(budget);
                r.reasoning_effort.get_or_insert(ReasoningEffort::High);
            }
            "adaptive" => {
                r.reasoning_effort.get_or_insert(ReasoningEffort::High);
            }
            _ => bail!("unknown thinking mode"),
        }
    }
    let nested = opt::<bool>(&v["chat_template_kwargs"], "enable_thinking")?;
    let top = opt::<bool>(v, "enable_thinking")?;
    ensure!(
        nested.is_none() || top.is_none() || nested == top,
        "conflicting enable_thinking"
    );
    if let Some(enable) = nested.or(top) {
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

pub(super) fn parse(protocol: Protocol, v: &Value, defaults: &crate::Defaults) -> Result<Call> {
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
    tools(protocol, v, &mut r)?;
    r.tool_choice = choice(v)?;
    r.parallel_tool_calls = if protocol == Protocol::Messages {
        !opt::<bool>(&v["tool_choice"], "disable_parallel_tool_use")?.unwrap_or(false)
    } else {
        opt(v, "parallel_tool_calls")?.unwrap_or(true)
    };
    if matches!(r.tool_choice, ToolChoice::Named(_)) {
        r.parallel_tool_calls = false;
    }
    r.json_schema = schema(protocol, v)?;
    if r.json_schema.is_some() {
        r.response_format = Some(match protocol {
            Protocol::Chat => v["response_format"].clone(),
            Protocol::Responses if v["text"]["format"]["type"] == "json_object" => {
                json!({"type":"json_object"})
            }
            Protocol::Responses => {
                let mut format = v["text"]["format"].clone();
                format.as_object_mut().unwrap().shift_remove("type");
                json!({"type":"json_schema","json_schema":format})
            }
            Protocol::Messages => {
                json!({"type":"json_schema","json_schema":{"schema":r.json_schema,"strict":true}})
            }
        });
    }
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
    defaults.apply(protocol, v, &mut r)?;
    r.validate()?;
    Ok(Call {
        protocol,
        model,
        request: r,
        stream,
        include_usage,
    })
}
