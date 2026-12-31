// SPDX-License-Identifier: Apache-2.0
// Native formats and grammar conventions adapted from Splash 1.9.3 server/tool_schema.py.
//! Model-native grammars for explicit tool restrictions. Ordinary auto
//! choice bypasses the matcher entirely.
use anyhow::{ensure, Context, Result};
use bq_core::{Family, Request, Tool, ToolChoice};
use bq_tokenizer::Codec;
use serde_json::{json, Value};

fn literal(s: &str) -> String {
    Value::String(s.into()).to_string()
}

fn tag(codec: &Codec, s: &str) -> Result<String> {
    let id = codec
        .token_id(s)
        .with_context(|| format!("missing tool control token {s}"))?;
    Ok(format!("<[{id}]>"))
}

// Tagged call formats express string values verbatim, other values as JSON.
// Keep the final JSON Schema check even for a grammar-constrained tool.
fn tagged(
    tool: &Tool,
    index: usize,
    family: Family,
    codec: &Codec,
    rules: &mut Vec<String>,
) -> Result<String> {
    let (start, end) = match family {
        Family::Flint => (
            format!("{} {}", tag(codec, "<tool_call>")?, literal(&tool.name)),
            tag(codec, "</tool_call>")?,
        ),
        Family::Muse => (
            format!(
                "{} {} {}",
                literal(&format!(" to={}", tool.name)),
                tag(codec, "<|message|>")?,
                literal(&format!(
                    "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                    tool.name
                ))
            ),
            literal("</atem:invoke>\n</atem:function_calls>"),
        ),
        _ => (
            format!(
                "{} {}",
                tag(codec, "<tool_call>")?,
                literal(&format!("\n<function={}>\n", tool.name))
            ),
            format!(
                "{} {}",
                literal("</function>\n"),
                tag(codec, "</tool_call>")?
            ),
        ),
    };
    // Free (non-strict) arguments are not restricted to schema order.
    if !tool.strict {
        let (open, mid, close) = match family {
            Family::Flint => (
                tag(codec, "<arg_key>")?,
                format!(
                    "{} {}",
                    tag(codec, "</arg_key>")?,
                    tag(codec, "<arg_value>")?
                ),
                tag(codec, "</arg_value>")?,
            ),
            Family::Muse => (
                literal("<atem:parameter name=\""),
                literal("\">"),
                literal("</atem:parameter>\n"),
            ),
            _ => (
                literal("<parameter="),
                literal(">\n"),
                literal("\n</parameter>\n"),
            ),
        };
        let value = format!("value_{index}");
        if family == Family::Flint {
            rules.push(format!("{value}: TEXT {close}"));
        } else {
            rules.push(format!("{value}[suffix={close}]: /(?s:.*)/"));
        }
        return Ok(format!(
            "{start} ({open} /[^<>\"\\r\\n]+/ {mid} {value})* {end}"
        ));
    }
    let mut body = start;
    if let Some(props) = tool.parameters["properties"].as_object() {
        for (j, (name, prop)) in props.iter().enumerate() {
            ensure!(
                !name.contains(['<', '>', '\n', '\r', '"']),
                "invalid tagged parameter name"
            );
            let (open, mut close) = match family {
                Family::Flint => (
                    format!(
                        "{} {} {} {}",
                        tag(codec, "<arg_key>")?,
                        literal(name),
                        tag(codec, "</arg_key>")?,
                        tag(codec, "<arg_value>")?
                    ),
                    tag(codec, "</arg_value>")?,
                ),
                Family::Muse => (
                    literal(&format!("<atem:parameter name=\"{name}\">")),
                    literal("</atem:parameter>\n"),
                ),
                _ => (
                    literal(&format!("<parameter={name}>\n")),
                    literal("\n</parameter>\n"),
                ),
            };
            let key = format!("arg_{index}_{j}");
            let expr = if matches!(
                prop["type"].as_str(),
                Some("integer" | "number" | "boolean" | "array" | "object" | "null")
            ) && !prop.to_string().contains("\"$ref\"")
            {
                format!("%json {prop}")
            } else if family == Family::Flint {
                "TEXT".to_owned()
            } else if prop["type"] == "string"
                && prop["enum"]
                    .as_array()
                    .is_some_and(|a| !a.is_empty() && a.iter().all(Value::is_string))
            {
                prop["enum"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(Value::to_string)
                    .collect::<Vec<_>>()
                    .join(" | ")
            } else {
                // A greedy regex would absorb part of the closing tag.
                let suffix = std::mem::take(&mut close);
                rules.push(format!("{key}[suffix={suffix}]: /(?s:.*)/"));
                String::new()
            };
            if !expr.is_empty() {
                rules.push(format!("{key}: {expr}"));
            }
            let required = tool.parameters["required"]
                .as_array()
                .is_some_and(|a| a.iter().any(|v| v == name));
            body.push_str(&format!(
                " ({open} {key} {close}){}",
                if required { "" } else { "?" }
            ));
        }
    }
    Ok(format!("{body} {end}"))
}

pub(super) fn grammar(r: &Request, codec: &Codec, thinking: bool) -> Result<String> {
    let family = codec.family;
    let token = |s: &str| tag(codec, s);
    let mut rules = vec!["TEXT: /(?s:.*)/".to_string(), r"WS: /[ \t\r\n]*/".into()];
    let text = if let Some(schema) = &r.json_schema {
        rules.push(format!("answer_json: %json {schema}"));
        "answer_json"
    } else {
        "TEXT"
    };
    let (lead, answer) = match family {
        Family::Inkling => {
            let start = token("<|message_model|>")?;
            let end = token("<|end_message|>")?;
            (
                if thinking {
                    format!("TEXT {end} WS")
                } else {
                    format!(
                        "({start} {} TEXT {end} WS)?",
                        token("<|content_thinking|>")?
                    )
                },
                if r.json_schema.is_some() {
                    format!("{start} {} {text} {end}", token("<|content_text|>")?)
                } else {
                    format!("({start} {} TEXT {end})*", token("<|content_text|>")?)
                },
            )
        }
        Family::Muse => {
            let start = token("<|start|>")?;
            let msg = token("<|message|>")?;
            let end = token("<|eom|>")?;
            (
                format!(
                    "({} {msg} TEXT {end} {start} {})*",
                    literal(" to=self"),
                    literal("assistant")
                ),
                format!("{} {msg} {text} {end}?", literal(" to=user")),
            )
        }
        Family::Nemo => (
            format!("({} TEXT {} WS)?", token("[THINK]")?, token("[/THINK]")?),
            text.into(),
        ),
        Family::Flint => (
            format!("({} TEXT {} WS)?", token("<think>")?, token("</think>")?),
            text.into(),
        ),
        _ if thinking => (format!("TEXT {} WS", token("</think>")?), text.into()),
        _ => (String::new(), text.into()),
    };
    let mut choices = vec![];
    if r.uses_tools() {
        for (i, tool) in r.tools.iter().enumerate() {
            if matches!(&r.tool_choice, ToolChoice::Named(n) if &tool.name!=n) {
                continue;
            }
            let call = match family {
                Family::Inkling | Family::Nemo => {
                    let schema = if tool.strict {
                        tool.parameters.clone()
                    } else {
                        json!({"type":"object"})
                    };
                    rules.push(format!("args_{i}: %json {schema}"));
                    let name = literal(&tool.name);
                    if family == Family::Inkling {
                        let prefix = literal(&format!("{{\"name\":{name},\"args\":"));
                        format!(
                            "{} {name} {} {prefix} args_{i} \"}}\" {}",
                            token("<|message_model|>")?,
                            token("<|content_invoke_tool_json|>")?,
                            token("<|end_message|>")?
                        )
                    } else {
                        format!(
                            "{} {name} {} args_{i}",
                            token("[TOOL_CALLS]")?,
                            token("[ARGS]")?
                        )
                    }
                }
                _ => tagged(tool, i, family, codec, &mut rules)?,
            };
            rules.push(format!("call_{i}: {call}"));
            choices.push(format!("call_{i}"));
        }
    }
    let body = if choices.is_empty() {
        answer
    } else {
        rules.push(format!("call: {}", choices.join(" | ")));
        let parallel = r.parallel_tool_calls && !matches!(r.tool_choice, ToolChoice::Named(_));
        // Explicit constraints still allow ordinary text beside calls. For
        // structured answers the schema applies only on the no-call branch.
        let free = if family == Family::Inkling {
            format!(
                "({} {} TEXT {})*",
                token("<|message_model|>")?,
                token("<|content_text|>")?,
                token("<|end_message|>")?
            )
        } else {
            "TEXT".into()
        };
        let calls = if family == Family::Muse {
            let end = token("<|eom|>")?;
            if parallel {
                format!(
                    "call ({end} {} {} call)* {end}?",
                    token("<|start|>")?,
                    literal("assistant")
                )
            } else {
                format!("call {end}?")
            }
        } else if !parallel {
            "call WS".to_owned()
        } else if family == Family::Nemo {
            "call+".to_owned()
        } else {
            format!("call ({free} call)* {free}")
        };
        if r.tool_choice != ToolChoice::Auto {
            calls
        } else if r.json_schema.is_some() || family == Family::Muse {
            format!("({answer} | {calls})")
        } else if parallel && family != Family::Nemo {
            format!("({free} call)* {free}")
        } else {
            format!("{free} ({calls})?")
        }
    };
    Ok(format!(
        "%llguidance {{}}\nstart: {lead} {body}\n{}\n",
        rules.join("\n")
    ))
}
