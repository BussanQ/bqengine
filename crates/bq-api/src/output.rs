use crate::Protocol;
use bq_core::{FinishReason, Response, ToolCall, Usage};
use serde_json::{json, Value};

pub(crate) fn reason(reason: FinishReason, stop: bool, p: Protocol) -> &'static str {
    match (p, reason) {
        (Protocol::Messages, FinishReason::Stop) if stop => "stop_sequence",
        (Protocol::Messages, FinishReason::Stop) => "end_turn",
        (Protocol::Messages, FinishReason::Length) => "max_tokens",
        (Protocol::Messages, FinishReason::ToolCalls) => "tool_use",
        (_, FinishReason::Cancelled) => "cancelled",
        (_, FinishReason::Stop) => "stop",
        (_, FinishReason::Length) => "length",
        (_, FinishReason::ToolCalls) => "tool_calls",
    }
}

pub(crate) fn usage(p: Protocol, u: Usage) -> Value {
    match p {
        Protocol::Chat => {
            json!({"prompt_tokens":u.input_tokens,"completion_tokens":u.output_tokens,"total_tokens":u.total(),
            "prompt_tokens_details":{"cached_tokens":u.cached_tokens},"completion_tokens_details":{"reasoning_tokens":u.reasoning_tokens}})
        }
        Protocol::Responses => {
            json!({"input_tokens":u.input_tokens,"output_tokens":u.output_tokens,"total_tokens":u.total(),
            "input_tokens_details":{"cached_tokens":u.cached_tokens},"output_tokens_details":{"reasoning_tokens":u.reasoning_tokens}})
        }
        Protocol::Messages => {
            json!({"input_tokens":u.input_tokens.saturating_sub(u.cached_tokens),"cache_read_input_tokens":u.cached_tokens,
            "cache_creation_input_tokens":0,"output_tokens":u.output_tokens})
        }
    }
}

pub(crate) fn tool(p: Protocol, t: &ToolCall) -> Value {
    match p {
        Protocol::Chat => {
            json!({"id":t.id,"type":"function","function":{"name":t.name,"arguments":t.arguments.to_string()}})
        }
        Protocol::Responses => {
            json!({"type":"function_call","id":format!("fc_{}",t.id),"call_id":t.id,
            "name":t.name,"arguments":t.arguments.to_string(),"status":"completed"})
        }
        Protocol::Messages => {
            json!({"type":"tool_use","name":t.name,"id":t.id,"input":t.arguments})
        }
    }
}
pub(crate) fn response_item(id: u64, index: usize, thinking: bool, content: Option<&str>) -> Value {
    if thinking {
        json!({"type":"reasoning","id":format!("rs_{id}_{index}"),"summary":
            content.map(|s|vec![json!({"type":"summary_text","text":s})]).unwrap_or_default()})
    } else {
        json!({"type":"message","role":"assistant","id":format!("msg_{id}_{index}"),
            "status":if content.is_some(){"completed"}else{"in_progress"},"content":
                content.map(|s|vec![json!({"type":"output_text","text":s,"annotations":[]})]).unwrap_or_default()})
    }
}

pub(crate) fn response(p: Protocol, r: &Response, model: &str, created: u64) -> Value {
    let id = r.id;
    let reason = reason(r.finish_reason, r.stop_sequence.is_some(), p);
    let usage = usage(p, r.usage);
    let tools = r.tool_calls.iter().map(|t| tool(p, t)).collect::<Vec<_>>();
    match p {
        Protocol::Chat => {
            let mut message = json!({"role":"assistant","content":r.text});
            if !r.reasoning.is_empty() {
                message["reasoning_content"] = r.reasoning.clone().into();
            }
            if !tools.is_empty() {
                if r.text.is_empty() {
                    message["content"] = Value::Null;
                }
                message["tool_calls"] = tools.into();
            }
            json!({"id":format!("chatcmpl-{id}"),"object":"chat.completion","created":created,"model":model,
                "choices":[{"index":0,"message":message,"finish_reason":reason}],"usage":usage})
        }
        Protocol::Messages => {
            let mut content = vec![];
            if !r.reasoning.is_empty() {
                content.push(json!({"type":"thinking","thinking":r.reasoning}));
            }
            if !r.text.is_empty() || (tools.is_empty() && content.is_empty()) {
                content.push(json!({"type":"text","text":r.text}));
            }
            content.extend(tools);
            json!({"type":"message","id":format!("msg_{id}"),"role":"assistant","model":model,
                "content":content,"usage":usage,"stop_reason":reason,"stop_sequence":r.stop_sequence})
        }
        Protocol::Responses => {
            let mut output = vec![];
            if !r.reasoning.is_empty() {
                output.push(response_item(id, output.len(), true, Some(&r.reasoning)));
            }
            if !r.text.is_empty() || (output.is_empty() && tools.is_empty()) {
                let mut item = response_item(id, output.len(), false, Some(&r.text));
                if r.finish_reason == FinishReason::Length {
                    item["status"] = "incomplete".into();
                }
                output.push(item);
            }
            output.extend(tools);
            responses(id, model, created, r.finish_reason, usage, output)
        }
    }
}

pub(crate) fn responses(
    id: u64,
    model: &str,
    created: u64,
    finish: FinishReason,
    usage: Value,
    output: Vec<Value>,
) -> Value {
    let status = match finish {
        FinishReason::Length => "incomplete",
        FinishReason::Cancelled => "cancelled",
        _ => "completed",
    };
    let details = (finish == FinishReason::Length).then(|| json!({"reason":"max_output_tokens"}));
    let mut result = json!({"id":format!("resp_{id}"),"object":"response","created_at":created,"model":model,"status":status,
        "incomplete_details":details,"usage":usage,"error":null});
    result["output"] = output.into();
    result
}
