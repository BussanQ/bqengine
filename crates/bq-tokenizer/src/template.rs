use super::Codec;
use anyhow::{anyhow, bail, ensure, Context, Result};
use bq_core::{Family, Input, MediaKind, Message, Part, ReasoningEffort, Request, Role};
use minijinja::{
    value::{Kwargs, Serde, Value as Jinja},
    Environment, Error, ErrorKind,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io;

pub struct Rendered {
    pub ids: Vec<u32>,
    pub head: usize,
    pub tail: usize,
    pub thinking: bool,
}

pub(crate) struct Template {
    env: Environment<'static>,
    vars: Value,
    has_template: bool,
    inline_tools: bool,
    named_tools: bool,
}

struct Output(Vec<u8>);
impl io::Write for Output {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.0.len().saturating_add(data.len()) > 32 << 20 {
            return Err(io::Error::other("rendered prompt exceeds 32 MiB"));
        }
        self.0.extend_from_slice(data);
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

// Transformers uses Python's json.dumps, without the HTML escaping of Jinja's
// web filter. Separators inside string literals must stay untouched.
fn tojson(v: &Jinja, indent: Option<usize>, kw: Kwargs) -> Result<String, Error> {
    let indent = indent.or(kw.get("indent")?);
    let sort = kw.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let ascii = kw.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    let separators = kw.get::<Option<Vec<String>>>("separators")?;
    kw.assert_all_used()?;
    let mut value = serde_json::to_value(v)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    if sort {
        value.sort_all_objects();
    }
    let mut text = if let Some(n) = indent {
        use serde::Serialize;
        let mut out = vec![];
        let spaces = vec![b' '; n.min(16)];
        let mut ser = serde_json::Serializer::with_formatter(
            &mut out,
            serde_json::ser::PrettyFormatter::with_indent(&spaces),
        );
        value
            .serialize(&mut ser)
            .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
        String::from_utf8(out).unwrap()
    } else {
        let (comma, colon) = match separators.as_deref() {
            Some([a, b]) => (a.as_str(), b.as_str()),
            None => (", ", ": "),
            _ => {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "expected two JSON separators",
                ))
            }
        };
        let mut out = String::new();
        let (mut string, mut escaped) = (false, false);
        for c in value.to_string().chars() {
            match c {
                ',' if !string => out.push_str(comma),
                ':' if !string => out.push_str(colon),
                _ => out.push(c),
            }
            if c == '"' && !escaped {
                string = !string;
            }
            escaped = c == '\\' && !escaped;
        }
        out
    };
    if ascii {
        text = text
            .encode_utf16()
            .map(|u| {
                if u > 127 {
                    format!("\\u{u:04x}")
                } else {
                    (u as u8 as char).to_string()
                }
            })
            .collect();
    }
    Ok(text)
}

fn effort(family: Family, eff: ReasoningEffort) -> &'static str {
    use ReasoningEffort::*;
    match (family, eff) {
        (Family::Nemo, None | Minimal | Low) => "low",
        (Family::Nemo, Medium | High) => "high",
        (Family::Nemo, Xhigh | Max) => "max",
        (_, None) => "none",
        (_, Minimal) => "minimal",
        (_, Low) => "low",
        (_, Medium) => "medium",
        (_, High) => "high",
        (_, Xhigh) => "xhigh",
        (_, Max) => "max",
    }
}

fn messages(input: &[Message], family: Family, r: &Request, inline: bool) -> Result<Vec<Value>> {
    let mut messages = Vec::new();
    let mut names = HashMap::new();
    let mut system = vec![];
    let mut later = r
        .tool_declarations
        .iter()
        .filter_map(|(at, tools)| Some(((*at)?, tools)))
        .peekable();
    for (index, m) in input.iter().enumerate() {
        let declaration = later.next_if(|(at, _)| *at == index);
        if let Some((_, tools)) = declaration {
            if inline {
                messages.push(json!({"role":"system","tools":tools}));
            }
        }
        if matches!(m.role, Role::System | Role::Developer)
            && m.parts
                .iter()
                .all(|p| matches!(p,Part::Text(t) if t.is_empty()))
            && (declaration.is_some() || (messages.is_empty() && !r.tool_declarations.is_empty()))
        {
            continue;
        }
        let mut content = vec![];
        let mut reasoning = String::new();
        let mut calls = vec![];
        let mut results = vec![];
        for part in &m.parts {
            match part {
                Part::Text(s) => content.push(json!({"type":"text","text":s})),
                Part::Reasoning(s) => reasoning.push_str(s),
                Part::Media(v) => match v.kind {
                    MediaKind::Image => {
                        content.push(json!({"type":"image_url","image_url":{"url":"image"}}))
                    }
                    MediaKind::Video => {
                        content.push(json!({"type":"video_url","video_url":{"url":"video"}}))
                    }
                    MediaKind::Pdf => bail!("render PDF pages before tokenization"),
                },
                Part::ToolCall(t) => {
                    names.insert(t.id.as_str(), t.name.as_str());
                    calls.push(json!({"type":"function","id":t.id,"function":{"name":t.name,"arguments":t.arguments}}));
                }
                Part::ToolResult {
                    id,
                    content,
                    is_error,
                } => {
                    let mut result = json!({"role":"tool","tool_call_id":id,"content":content,"is_error":is_error});
                    if let Some(name) = names.get(id.as_str()) {
                        result["name"] = (*name).into();
                    }
                    results.push(result);
                }
            }
        }
        let content = if content.iter().all(|p| p["type"] == "text")
            && (content.len() < 2 || !matches!(family, Family::Inkling | Family::Muse))
        {
            Value::String(content.iter().filter_map(|p| p["text"].as_str()).collect())
        } else {
            Value::Array(content)
        };
        if matches!(m.role, Role::System | Role::Developer) && messages.is_empty() {
            system.push(
                content
                    .as_str()
                    .context("system prompt must contain only text")?
                    .to_owned(),
            );
            continue;
        }
        if !results.is_empty() {
            messages.extend(results);
            if content == "" {
                continue;
            }
        }
        let role = if m.role == Role::Developer {
            Role::System
        } else {
            m.role
        };
        let mut item = json!({"role":role,"content":content});
        if !calls.is_empty() {
            item["tool_calls"] = calls.into();
        }
        if !reasoning.is_empty() {
            item["reasoning_content"] = reasoning.into();
        }
        messages.push(item);
    }
    if !system.is_empty() {
        messages.insert(0, json!({"role":"system","content":system.join("\n\n")}));
    }
    Ok(messages)
}

impl Template {
    pub(crate) fn new(family: Family, source: Option<&str>, config: &Value) -> Result<Self> {
        let mut env = Environment::new();
        env.set_fuel(Some(20_000_000));
        env.set_recursion_limit(128);
        env.set_syntax(
            minijinja::syntax::SyntaxConfig::builder()
                .lstrip_blocks(true)
                .trim_blocks(true)
                .build()?,
        );
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |message: String| -> Result<String, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        env.add_function("strftime_now", |fmt: String| -> Result<String, Error> {
            let format = chrono::format::StrftimeItems::new(&fmt);
            if fmt.len() > 512
                || format
                    .clone()
                    .any(|v| matches!(v, chrono::format::Item::Error))
            {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "invalid date format",
                ));
            }
            Ok(chrono::Local::now().format_with_items(format).to_string())
        });
        env.add_filter("tojson", tojson);
        let source = if family == Family::Nemo {
            Some(include_str!("../templates/nemochonk.jinja"))
        } else {
            source.filter(|s| !s.trim().is_empty())
        };
        let mut inline_tools = false;
        if let Some(s) = source {
            ensure!(s.len() <= 2 << 20, "chat template too large");
            // The Transformers generation extension records spans for training.
            let tags = regex::Regex::new(r"\{%(-?)\s*(?:end)?generation\s*(-?)%\}")?;
            let mut src = tags.replace_all(s, "{#$1 $2#}").into_owned();
            // Inkling emits declarations as independent system frames. Use
            // its own formatting macro for declarations inside the history.
            if family == Family::Inkling && src.contains(">tool_declare<") {
                let each = "{%- for message in messages -%}";
                if let (Some(a), Some(b), Some(i)) = (
                    src.find("{%- if tools -%}"),
                    src.find("{%- set state = namespace(effort_emitted"),
                    src.find(each),
                ) {
                    if a < b && b < i {
                        let body = &src[a..b];
                        let declaration=format!("{{%- if message.tools -%}}{{%- with tools = message.tools -%}}{body}{{%- endwith -%}}{{%- continue -%}}{{%- endif -%}}");
                        src.insert_str(i + each.len(), &declaration);
                        inline_tools = true;
                    }
                }
            }
            env.add_template_owned("chat", src)
                .context("parsing model chat template")?;
        }
        let named = config["chat_template"]["tool_use"].as_str().or_else(|| {
            config["chat_template"]
                .as_array()?
                .iter()
                .find(|t| t["name"] == "tool_use")?["template"]
                .as_str()
        });
        if let Some(source) = named {
            ensure!(source.len() <= 2 << 20, "tool template too large");
            let tags = regex::Regex::new(r"\{%(-?)\s*(?:end)?generation\s*(-?)%\}")?;
            env.add_template_owned(
                "tool_use",
                tags.replace_all(source, "{#$1 $2#}").into_owned(),
            )
            .context("parsing tool template")?;
        }
        let mut vars = json!({});
        for (k, v) in config
            .as_object()
            .context("expected tokenizer config object")?
        {
            if k.ends_with("_token") {
                if let Some(s) = v.as_str().or_else(|| v.get("content")?.as_str()) {
                    vars[k] = s.into();
                }
            }
        }
        Ok(Self {
            env,
            vars,
            has_template: source.is_some(),
            inline_tools,
            named_tools: named.is_some(),
        })
    }

    fn render(
        &self,
        family: Family,
        r: &Request,
        chat: &[Message],
        prompts: Option<&crate::prompt::Prompts>,
    ) -> Result<String> {
        ensure!(
            self.has_template,
            "this tokenizer needs a local chat_template.jinja for chat requests"
        );
        let named = self.named_tools && !r.tools.is_empty();
        let inline = self.inline_tools && !named;
        let mut args = self.vars.clone();
        let mut client = Value::Object(r.chat_template_kwargs.clone());
        client["messages"] = messages(chat, family, r, inline)?.into();
        if let Some(keep) = r.preserve_thinking {
            args["preserve_thinking"] = keep.into();
        }
        args["add_generation_prompt"] = true.into();
        if !r.tools.is_empty() {
            let mut declared = serde_json::Map::new();
            for (at, tools) in &r.tool_declarations {
                if inline && at.is_some() {
                    continue;
                }
                for tool in tools {
                    let name = tool["function"]["name"].as_str().context("unnamed tool")?;
                    declared.insert(name.into(), tool.clone());
                }
            }
            let tools: Vec<_> = if r.tool_declarations.is_empty() {
                r.tools
                    .iter()
                    .map(|t| json!({"type":"function","function":t}))
                    .collect()
            } else {
                declared.into_values().collect()
            };
            if !tools.is_empty() {
                client["tools"] = tools.into();
            }
        }
        if let Some(format) = &r.response_format {
            client["response_format"] = format.clone();
        }
        if let Some(p) = prompts {
            p.quote(&mut client);
        }
        args.as_object_mut()
            .unwrap()
            .append(client.as_object_mut().unwrap());
        let selected = r.reasoning_effort;
        let mut alternatives = vec![selected.map(|e| effort(family, e))];
        match selected {
            Some(ReasoningEffort::None) => alternatives.push(Some("off")),
            Some(ReasoningEffort::Minimal) => alternatives.push(Some("low")),
            Some(ReasoningEffort::Medium) => alternatives.push(Some("high")),
            Some(ReasoningEffort::Xhigh) => alternatives.extend([Some("max"), Some("high")]),
            Some(ReasoningEffort::Max) => alternatives.extend([Some("xhigh"), Some("high")]),
            _ => {}
        }
        let template = self
            .env
            .get_template(if named { "tool_use" } else { "chat" })?;
        let mut failure = None;
        for name in alternatives {
            if let Some(e) = name {
                args["enable_thinking"] = (!matches!(e, "off" | "none")).into();
                args["reasoning_effort"] = e.into();
            }
            let mut output = Output(Vec::new());
            match template.render_captured_to(Serde(&args), &mut output) {
                Ok(_) => return Ok(String::from_utf8(output.0)?),
                Err(e) if e.kind() == ErrorKind::InvalidOperation => {
                    failure = Some(e);
                }
                Err(e) => return Err(e.into()),
            }
        }
        Err(anyhow!(failure.unwrap())).context("rendering model chat template")
    }
}

impl Codec {
    pub fn set_chat_template(&mut self, source: &str) -> Result<()> {
        ensure!(
            !source.trim().is_empty() && source.len() <= 2 << 20,
            "invalid chat template size"
        );
        let tags = regex::Regex::new(r"\{%(-?)\s*(?:end)?generation\s*(-?)%\}")?;
        self.template
            .env
            .add_template_owned("chat", tags.replace_all(source, "{#$1 $2#}").into_owned())
            .context("parsing custom chat template")?;
        self.clear_prompt_cache();
        self.template.has_template = true;
        self.template.inline_tools = false;
        self.template.named_tools = false;
        Ok(())
    }
    /// Templates see structured media placeholders. Their pixels are attached
    /// separately, so they can never be interpreted as template expressions.
    pub fn render(&self, r: &Request) -> Result<Rendered> {
        Ok(self.render_turn(r)?.0)
    }
    pub fn render_turn(&self, r: &Request) -> Result<(Rendered, Option<crate::OpenTurn>)> {
        let chat = match &r.input {
            Input::Text(s) => {
                return Ok((
                    Rendered {
                        ids: self.prompt(s)?,
                        head: 0,
                        tail: 0,
                        thinking: false,
                    },
                    None,
                ))
            }
            Input::Tokens(ids) => {
                return Ok((
                    Rendered {
                        ids: ids.clone(),
                        head: 0,
                        tail: 0,
                        thinking: false,
                    },
                    None,
                ))
            }
            Input::Chat(messages) => messages,
        };
        let s = self
            .template
            .render(self.family, r, chat, Some(&self.prompts))?;
        let thinking = [
            "<think>",
            "[THINK]",
            "<|message_model|><|content_thinking|>",
            "<|start|>assistant to=self<|message|>",
        ]
        .iter()
        .any(|t| s.trim_end().ends_with(t));
        let (user, boundary) = match self.family {
            Family::Inkling => ("<|message_user|>", "<|end_message|>"),
            Family::Flint => ("<|user|>", "<|assistant|>"),
            Family::Nemo => ("[INST]", "[/INST]"),
            Family::Muse => ("<|start|>user", "<|eot|>"),
            _ => ("<|im_start|>user", "<|im_end|>"),
        };
        let ids = self.prompts.encode(self, &s, &r.cache_salt, boundary)?;
        let marker = self.encode(user)?;
        let head = if marker.is_empty() {
            0
        } else {
            ids.windows(marker.len())
                .position(|v| v == marker)
                .unwrap_or(0)
        };
        let tail = self
            .token_id(boundary)
            .and_then(|v| ids.iter().rposition(|&i| i == v))
            .map(|i| ids.len() - i - 1)
            .unwrap_or(0);
        let turn = self.prompts.open(self, &s, &ids, &r.cache_salt);
        Ok((
            Rendered {
                head: head.min(ids.len() - tail),
                tail,
                thinking,
                ids,
            },
            turn,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bq_core::ToolCall;
    #[test]
    fn preserve_history_and_python_filters() {
        let source = r#"{%- for m in messages -%}{{ m.role }}={{ m.content.strip() }}{% if m.tool_calls %}{{ m.tool_calls[0].function.arguments | tojson(ensure_ascii=false) }}{% endif %}|{%- endfor -%}{{ reasoning_effort }}"#;
        let tpl = Template::new(Family::Qwen4, Some(source), &json!({})).unwrap();
        let msgs = vec![
            Message::system("a"),
            Message::system("b"),
            Message::user(" x "),
            Message {
                role: Role::Assistant,
                parts: vec![Part::ToolCall(ToolCall {
                    id: "1".into(),
                    name: "lookup".into(),
                    arguments: json!({"city":"杭州"}),
                })],
            },
            Message {
                role: Role::Tool,
                parts: vec![Part::ToolResult {
                    id: "1".into(),
                    content: "22".into(),
                    is_error: false,
                }],
            },
        ];
        let mut r = Request::chat(msgs.clone());
        r.reasoning_effort = Some(ReasoningEffort::High);
        assert_eq!(
            tpl.render(Family::Qwen4, &r, &msgs, None).unwrap(),
            "system=a\n\nb|user=x|assistant={\"city\": \"杭州\"}|tool=22|high"
        );
    }
    #[test]
    fn preserve_thinking_is_decided_by_template() {
        let source = r#"{{mode}}{% for m in messages %}[{% if preserve_thinking or loop.last %}{{m.reasoning_content|default('')}}{% endif %}]{% endfor %}"#;
        let tpl = Template::new(Family::Inkling, Some(source), &json!({})).unwrap();
        let trace = |s: &str| Message {
            role: Role::Assistant,
            parts: vec![Part::Reasoning(s.into()), Part::Text("reply".into())],
        };
        let msgs = vec![
            Message::user("hi"),
            trace("old"),
            Message::user("again"),
            trace("current"),
        ];
        let mut r = Request::chat(msgs.clone());
        r.chat_template_kwargs.insert("mode".into(), "test".into());
        r.preserve_thinking = Some(false);
        assert_eq!(
            tpl.render(Family::Inkling, &r, &msgs, None).unwrap(),
            "test[][][][current]"
        );
        r.preserve_thinking = Some(true);
        assert_eq!(
            tpl.render(Family::Inkling, &r, &msgs, None).unwrap(),
            "test[][old][][current]"
        );
    }
    #[test]
    fn tool_template_selected_only_with_tools() {
        let config = json!({"chat_template":[{"name":"default","template":"chat"},{"name":"tool_use","template":"using {{tools[0].function.name}}"}]});
        let tpl = Template::new(Family::Qwen4, Some("chat"), &config).unwrap();
        let mut r = Request::user("hi");
        let render = |r: &Request| {
            tpl.render(Family::Qwen4, r, &[Message::user("hi")], None)
                .unwrap()
        };
        assert_eq!(render(&r), "chat");
        r.tools.push(bq_core::Tool {
            name: "lookup".to_string(),
            description: String::new(),
            parameters: json!({}),
            strict: false,
        });
        assert_eq!(render(&r), "using lookup");
    }
    #[test]
    fn local_mistral_template() {
        let tpl = Template::new(
            Family::Nemo,
            None,
            &json!({"bos_token":"<s>","eos_token":"</s>"}),
        )
        .unwrap();
        let r = Request::user("hello");
        let s = tpl
            .render(Family::Nemo, &r, &[Message::user("hello")], None)
            .unwrap();
        assert!(
            s.starts_with("<s>[MODEL_SETTINGS]") && s.ends_with("[INST]hello[/INST]"),
            "{s}"
        );
    }
}
