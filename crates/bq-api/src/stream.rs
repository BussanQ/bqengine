use super::{
    now,
    output::{reason, response_item, responses, tool, usage},
    Protocol,
};
use anyhow::{ensure, Result};
use bq_core::{Event, FinishReason, ToolCall, Usage};
use serde_json::{json, Value};

struct Pending {
    id: String,
    name: String,
    // Only Responses needs to repeat the original JSON on close.
    arguments: String,
}

/// Transforms engine events into JSON bodies only. The host adds transport
/// framing. Deltas can span several tokens, and one engine event may open
/// or close multiple protocol blocks.
pub struct Encoder {
    protocol: Protocol,
    model: String,
    usage: bool,
    id: u64,
    created: u64,
    index: usize,
    seq: u64,
    calls: usize,
    pending: Option<Pending>,
    block: Option<(bool, String)>,
    items: Vec<Value>,
    finished: bool,
    started: bool,
}
impl Encoder {
    pub fn new(protocol: Protocol, model: &str, include_usage: bool) -> Self {
        Self {
            protocol,
            model: model.into(),
            usage: include_usage,
            id: 0,
            created: now(),
            index: 0,
            seq: 0,
            calls: 0,
            pending: None,
            block: None,
            items: vec![],
            finished: false,
            started: false,
        }
    }
    fn chat(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({"object":"chat.completion.chunk","id":format!("chatcmpl-{}",self.id),
            "created":self.created,"model":self.model,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
    }
    fn start(&mut self, id: u64, input: u32, out: &mut Vec<Value>) {
        self.id = id;
        self.started = true;
        match self.protocol {
            Protocol::Chat => out.push(self.chat(json!({"role":"assistant","content":""}), None)),
            Protocol::Messages => {
                out.push(json!({"type":"message_start","message":{"id":format!("msg_{id}"),"type":"message","role":"assistant",
                    "model":self.model,"content":[],"stop_reason":null,"stop_sequence":null,
                    "usage":usage(self.protocol,Usage{input_tokens:input,..Default::default()})}}));
            }
            Protocol::Responses => {
                let response = json!({"id":format!("resp_{id}"),"object":"response","created_at":self.created,"model":self.model,
                    "status":"in_progress","error":null,"incomplete_details":null,"output":[],"usage":null});
                for name in ["response.created", "response.in_progress"] {
                    out.push(json!({"type":name,"response":response}));
                }
            }
        }
    }
    fn block_id(&self, think: bool) -> String {
        format!(
            "{}_{}_{}",
            if think { "rs" } else { "msg" },
            self.id,
            self.index
        )
    }
    fn close_block(&mut self, out: &mut Vec<Value>, incomplete: bool) {
        let Some((think, body)) = self.block.take() else {
            return;
        };
        let i = self.index;
        match self.protocol {
            Protocol::Chat => {}
            Protocol::Messages => out.push(json!({"type":"content_block_stop","index":i})),
            Protocol::Responses => {
                let id = self.block_id(think);
                let mut item = response_item(self.id, i, think, Some(&body));
                if think {
                    out.push(json!({"type":"response.reasoning_summary_text.done","item_id":id,"output_index":i,"summary_index":0,"text":body}));
                    out.push(json!({"type":"response.reasoning_summary_part.done","item_id":id,"output_index":i,"summary_index":0,
                        "part":item["summary"][0]}));
                } else {
                    if incomplete {
                        item["status"] = "incomplete".into();
                    }
                    out.push(json!({"type":"response.output_text.done","item_id":id,"output_index":i,"content_index":0,"text":body}));
                    out.push(json!({"type":"response.content_part.done","item_id":id,"output_index":i,"content_index":0,"part":item["content"][0]}));
                }
                out.push(json!({"type":"response.output_item.done","output_index":i,"item":item}));
                self.items.push(item);
            }
        }
        self.index += 1;
    }
    fn text(&mut self, think: bool, delta: &str, out: &mut Vec<Value>) {
        if self.protocol == Protocol::Chat {
            let key = if think {
                "reasoning_content"
            } else {
                "content"
            };
            out.push(self.chat(json!({key:delta}), None));
            return;
        }
        if !matches!(&self.block,Some((kind,_)) if *kind==think) {
            self.close_block(out, false);
            self.block = Some((think, String::new()));
            let i = self.index;
            if self.protocol == Protocol::Messages {
                let block = if think {
                    json!({"type":"thinking","thinking":""})
                } else {
                    json!({"type":"text","text":""})
                };
                out.push(json!({"type":"content_block_start","index":i,"content_block":block}));
            } else {
                let item = response_item(self.id, i, think, None);
                out.push(json!({"type":"response.output_item.added","output_index":i,"item":item}));
                let id = self.block_id(think);
                if think {
                    out.push(json!({"type":"response.reasoning_summary_part.added","item_id":id,"output_index":i,"summary_index":0,
                        "part":{"type":"summary_text","text":""}}));
                } else {
                    out.push(json!({"type":"response.content_part.added","item_id":id,"output_index":i,"content_index":0,
                        "part":{"type":"output_text","text":"","annotations":[]}}));
                }
            }
        }
        // Only Responses repeats a complete item when it closes the block.
        // Chat and Messages retain neither IDs nor text already forwarded.
        if self.protocol == Protocol::Responses {
            self.block.as_mut().unwrap().1.push_str(delta);
        }
        let i = self.index;
        if self.protocol == Protocol::Messages {
            let d = if think {
                json!({"type":"thinking_delta","thinking":delta})
            } else {
                json!({"type":"text_delta","text":delta})
            };
            out.push(json!({"type":"content_block_delta","index":i,"delta":d}));
        } else {
            let id = self.block_id(think);
            let item = if think {
                json!({"type":"response.reasoning_summary_text.delta","item_id":id,"output_index":i,"summary_index":0,"delta":delta})
            } else {
                json!({"type":"response.output_text.delta","item_id":id,"output_index":i,"content_index":0,"delta":delta})
            };
            out.push(item);
        }
    }
    fn begin_tool(&mut self, id: &str, name: &str, out: &mut Vec<Value>) -> Result<()> {
        ensure!(self.pending.is_none(), "overlapping tool frames");
        self.close_block(out, false);
        let i = self.index;
        match self.protocol {
            Protocol::Chat=>out.push(self.chat(json!({"tool_calls":[{"index":self.calls,"type":"function","id":id,"function":{"name":name,"arguments":""}}]}),None)),
            Protocol::Messages=>out.push(json!({"type":"content_block_start","index":i,"content_block":{"type":"tool_use","name":name,"id":id,"input":{}}})),
            Protocol::Responses=>out.push(json!({"type":"response.output_item.added","output_index":i,"item":{"type":"function_call","id":format!("fc_{id}"),"call_id":id,"name":name,"arguments":"","status":"in_progress"}})),
        }
        self.pending = Some(Pending {
            id: id.into(),
            name: name.into(),
            arguments: String::new(),
        });
        Ok(())
    }
    fn arguments(&mut self, delta: &str, out: &mut Vec<Value>) -> Result<()> {
        let call = self
            .pending
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("arguments outside tool frame"))?;
        let i = self.index;
        match self.protocol {
            Protocol::Chat=>out.push(self.chat(json!({"tool_calls":[{"index":self.calls,"function":{"arguments":delta}}]}),None)),
            Protocol::Messages=>out.push(json!({"type":"content_block_delta","index":i,"delta":{"type":"input_json_delta","partial_json":delta}})),
            Protocol::Responses=>{
                call.arguments.push_str(delta);
                out.push(json!({"type":"response.function_call_arguments.delta","item_id":format!("fc_{}",call.id),"output_index":i,"delta":delta}));
            }
        }
        Ok(())
    }
    fn end_tool(&mut self, incomplete: bool, out: &mut Vec<Value>) {
        let Some(call) = self.pending.take() else {
            return;
        };
        let i = self.index;
        match self.protocol {
            Protocol::Chat => (),
            Protocol::Messages => out.push(json!({"type":"content_block_stop","index":i})),
            Protocol::Responses => {
                let id = format!("fc_{}", call.id);
                if !incomplete {
                    out.push(json!({"type":"response.function_call_arguments.done","item_id":id,"output_index":i,"arguments":call.arguments,"name":call.name}));
                }
                let item = json!({"type":"function_call","id":id,"call_id":call.id,"name":call.name,"arguments":call.arguments,"status":if incomplete {"incomplete"} else {"completed"}});
                out.push(json!({"type":"response.output_item.done","output_index":i,"item":item}));
                self.items.push(item);
            }
        }
        self.calls += 1;
        self.index += 1;
    }
    fn tool(&mut self, call: &ToolCall, out: &mut Vec<Value>) -> Result<()> {
        if let Some(p) = &self.pending {
            ensure!(
                p.id == call.id && p.name == call.name,
                "mismatched tool frame"
            );
        } else if self.protocol == Protocol::Chat {
            // Callers can also supply a complete, non-incremental event.
            let mut block = tool(self.protocol, call);
            block["index"] = self.calls.into();
            out.push(self.chat(json!({"tool_calls":[block]}), None));
            self.calls += 1;
            self.index += 1;
            return Ok(());
        } else {
            self.begin_tool(&call.id, &call.name, out)?;
            self.arguments(&call.arguments.to_string(), out)?;
        }
        self.end_tool(false, out);
        Ok(())
    }
    fn finish(
        &mut self,
        finish: FinishReason,
        counts: Usage,
        stop_sequence: Option<&str>,
        out: &mut Vec<Value>,
    ) {
        self.finished = true;
        self.end_tool(true, out);
        let stop = reason(finish, stop_sequence.is_some(), self.protocol);
        let u = usage(self.protocol, counts);
        if self.protocol != Protocol::Chat
            && self.block.is_none()
            && self.index == 0
            && finish != FinishReason::Cancelled
        {
            self.text(false, "", out);
        }
        self.close_block(out, finish == FinishReason::Length);
        match self.protocol {
            Protocol::Chat => {
                out.push(self.chat(json!({}), Some(stop)));
                if self.usage {
                    let mut chunk = self.chat(json!({}), None);
                    chunk["usage"] = u;
                    chunk["choices"] = json!([]);
                    out.push(chunk);
                }
            }
            Protocol::Messages => {
                out.push(json!({"type":"message_delta","delta":{"stop_reason":stop,"stop_sequence":stop_sequence},"usage":u}));
                out.push(json!({"type":"message_stop"}));
            }
            Protocol::Responses => {
                let result = responses(
                    self.id,
                    &self.model,
                    self.created,
                    finish,
                    u,
                    std::mem::take(&mut self.items),
                );
                let kind = match finish {
                    FinishReason::Length => "response.incomplete",
                    FinishReason::Cancelled => "response.cancelled",
                    _ => "response.completed",
                };
                let mut final_event = json!({"type":kind});
                final_event["response"] = result;
                out.push(final_event);
            }
        }
    }

    pub fn push(&mut self, event: &Event) -> Result<Vec<Value>> {
        ensure!(
            self.started || matches!(event, Event::Start { .. }),
            "expected first stream event to be start"
        );
        ensure!(!self.finished, "event after completion");
        ensure!(
            !self.started || !matches!(event, Event::Start { .. }),
            "duplicate start"
        );
        let mut out = vec![];
        match event {
            Event::Start { id, input_tokens } => self.start(*id, *input_tokens, &mut out),
            Event::Progress { processed } => {
                out.push(json!({"type":"bqengine.prompt_progress","processed_tokens":processed}))
            }
            Event::Delta {
                text, reasoning, ..
            } => {
                if !reasoning.is_empty() {
                    self.text(true, reasoning, &mut out);
                }
                if !text.is_empty() {
                    self.text(false, text, &mut out);
                }
            }
            Event::ToolStart { id, name } => self.begin_tool(id, name, &mut out)?,
            Event::ToolArguments { delta } => self.arguments(delta, &mut out)?,
            Event::ToolCall { call } => self.tool(call, &mut out)?,
            Event::Done {
                reason,
                usage,
                stop_sequence,
                ..
            } => self.finish(*reason, *usage, stop_sequence.as_deref(), &mut out),
        }
        if self.protocol == Protocol::Responses {
            for item in &mut out {
                item["sequence_number"] = self.seq.into();
                self.seq += 1;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn forward_only_protocols_retain_no_reply_body() {
        for protocol in [Protocol::Chat, Protocol::Messages] {
            let mut encoder = Encoder::new(protocol, "test", false);
            let start = Event::Start {
                id: 1,
                input_tokens: 2,
            };
            encoder.push(&start).unwrap();
            assert!(encoder.push(&start).is_err());
            let event = Event::Delta {
                ids: vec![1; 1024],
                text: "a".repeat(4096),
                reasoning: String::new(),
            };
            for _ in 0..32 {
                encoder.push(&event).unwrap();
            }
            assert!(encoder.items.is_empty());
            assert!(encoder.block.as_ref().is_none_or(|x| x.1.is_empty()));
        }
    }
}
