use super::*;
use bq_core::*;
use serde_json::json;

fn fixtures() -> [Value; 3] {
    [
        json!({"model":"local","stream":true,"stream_options":{"include_usage":true},
        "messages":[{"role":"system","content":"read"},{"role":"user","content":"weather?"}],
        "max_completion_tokens":12,"temperature":0.75,"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],
        "tool_choice":{"type":"function","function":{"name":"weather"}}}),
        json!({"model":"local","instructions":"read","input":"weather?","stream":true,
        "max_output_tokens":12,"temperature":0.75,"tools":[{"type":"function","name":"weather","parameters":{"type":"object"}}],
        "tool_choice":{"type":"function","name":"weather"}}),
        json!({"model":"local","system":[{"type":"text","text":"read"}],"messages":[{"role":"user","content":"weather?"}],
        "stream":true,"max_tokens":12,"temperature":0.75,"tools":[{"name":"weather","input_schema":{"type":"object"}}],
        "tool_choice":{"type":"tool","name":"weather"}}),
    ]
}

fn events() -> Vec<Event> {
    vec![
        Event::Start {
            id: 7,
            input_tokens: 12,
        },
        Event::Delta {
            ids: vec![1],
            text: String::new(),
            reasoning: "why".into(),
        },
        Event::Delta {
            ids: vec![2],
            text: "hi".into(),
            reasoning: String::new(),
        },
        Event::ToolCall {
            call: ToolCall {
                id: "call_7".into(),
                name: "weather".into(),
                arguments: json!({"city":"杭州"}),
            },
        },
        Event::Done {
            reason: FinishReason::ToolCalls,
            usage: Usage {
                input_tokens: 12,
                output_tokens: 2,
                cached_tokens: 8,
                reasoning_tokens: 1,
            },
            metrics: Metrics::default(),
            stop_sequence: None,
        },
    ]
}

const PROTOCOLS: [Protocol; 3] = [Protocol::Chat, Protocol::Responses, Protocol::Messages];
#[test]
fn equivalent_tools_and_generation_fields() {
    for (p, body) in PROTOCOLS.into_iter().zip(fixtures()) {
        let c = Call::parse(p, &body).unwrap();
        assert_eq!(c.request.max_tokens, 12);
        assert_eq!(c.request.tool_choice, ToolChoice::Named("weather".into()));
        assert_eq!(c.request.sampling.temperature, 0.75);
        assert!(c.stream);
        let Input::Chat(m) = c.request.input else {
            panic!()
        };
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].role, Role::System);
    }
}
#[test]
fn protocol_streams_and_nonstream_items_agree() {
    for (p, body) in PROTOCOLS.into_iter().zip(fixtures()) {
        let c = Call::parse(p, &body).unwrap();
        let mut encoder = c.encoder("local");
        let mut collector = Collector::default();
        let mut chunks = vec![];
        let mut done = None;
        for e in events() {
            chunks.extend(encoder.push(&e).unwrap());
            done = collector.push(&e).unwrap();
        }
        let reply = c.response(&done.unwrap(), "local");
        match p {
            Protocol::Chat => {
                assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
                assert_eq!(chunks[2]["choices"][0]["delta"]["content"], "hi");
                assert_eq!(
                    chunks[3]["choices"][0]["delta"]["tool_calls"][0]["function"],
                    reply["choices"][0]["message"]["tool_calls"][0]["function"]
                );
                assert_eq!(chunks[4]["choices"][0]["finish_reason"], "tool_calls");
                assert_eq!(chunks.last().unwrap()["usage"]["total_tokens"], 14);
            }
            Protocol::Responses => {
                for (i, ch) in chunks.iter().enumerate() {
                    assert_eq!(ch["sequence_number"], i);
                }
                let last = chunks.last().unwrap();
                assert_eq!(last["type"], "response.completed");
                assert_eq!(last["response"]["output"], reply["output"]);
                assert_eq!(
                    last["response"]["usage"]["input_tokens_details"]["cached_tokens"],
                    8
                );
                assert_eq!(reply["output"][1]["content"][0]["text"], "hi");
            }
            Protocol::Messages => {
                assert_eq!(chunks[0]["type"], "message_start");
                assert_eq!(chunks.last().unwrap()["type"], "message_stop");
                let delta = &chunks[chunks.len() - 2];
                assert_eq!(delta["delta"]["stop_reason"], "tool_use");
                assert_eq!(delta["usage"]["input_tokens"], 4);
                let b = chunks
                    .iter()
                    .filter(|v| v["type"] == "content_block_stop")
                    .count();
                assert_eq!(b, 3);
                assert_eq!(reply["content"][2]["input"]["city"], "杭州");
            }
        }
        assert!(encoder.push(&events()[0]).is_err());
    }
}
#[test]
fn parses_histories_and_documents_and_rejects_external_fetches() {
    let m = json!({"max_tokens":256,"messages":[
        {"role":"assistant","content":[{"type":"tool_use","name":"read","input":{},"id":"abc"}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"abc","content":"ready"},
            {"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}}]}]});
    let c = Call::parse(Protocol::Messages, &m).unwrap();
    let Input::Chat(history) = c.request.input else {
        panic!()
    };
    assert!(matches!(
        &history[1].parts[..],
        [
            Part::ToolResult { .. },
            Part::Media(Media {
                kind: MediaKind::Pdf,
                ..
            })
        ]
    ));
    let r = json!({"input":[{"role":"user","content":"hello"},{"type":"reasoning","summary":[{"type":"summary_text","text":"why"}]},
        {"type":"function_call","call_id":"a","name":"sum","arguments":"{\"a\":1}"},
        {"type":"function_call_output","call_id":"a","output":"1"}]});
    let c = Call::parse(Protocol::Responses, &r).unwrap();
    let Input::Chat(history) = c.request.input else {
        panic!()
    };
    assert!(matches!(
        &history[1].parts[..],
        [Part::Reasoning(_), Part::ToolCall(_)]
    ));
    for url in [
        "file:///private.txt",
        "https://example.com",
        "data:image/png;base64,.",
    ] {
        let body = json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":url}}]}]});
        assert!(Call::parse(Protocol::Chat, &body).is_err());
    }
}
#[test]
fn structured_request_and_incomplete_response() {
    let schema =
        json!({"type":"object","required":["value"],"properties":{"value":{"type":"boolean"}}});
    let body = json!({"input":"x","text":{"format":{"type":"json_schema","schema":schema}},"cache_salt":"usr","reasoning":{"effort":"none"}});
    let c = Call::parse(Protocol::Responses, &body).unwrap();
    assert_eq!(c.request.json_schema, Some(schema));
    let mut enc = c.encoder("local");
    enc.push(&events()[0]).unwrap();
    let out = enc
        .push(&Event::Done {
            reason: FinishReason::Length,
            usage: Usage::default(),
            metrics: Metrics::default(),
            stop_sequence: None,
        })
        .unwrap();
    assert_eq!(
        out.last().unwrap()["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
}
#[test]
fn invalid_api_fields_never_default_silently() {
    for (field, value) in [
        ("n", json!(2)),
        ("temperature", json!(-1)),
        ("max_tokens", json!("one")),
        ("tool_choice", json!("invalid")),
        ("stop", json!([""])),
        ("timeout_ms", json!(0)),
        ("reasoning_effort", json!("fine")),
    ] {
        let body = json!({"messages":[{"role":"user","content":"hi"}],field:value});
        assert!(Call::parse(Protocol::Chat, &body).is_err(), "{field}");
    }
}

#[test]
fn implicit_output_limit_respects_protocol_and_explicit_limits() {
    let chat = json!({"messages":[{"role":"user","content":"天空为什么是蓝色"}]});
    let parse = Call::parse;
    for (protocol, mut body, fields) in [
        (
            Protocol::Chat,
            chat.clone(),
            &["max_completion_tokens", "max_tokens"][..],
        ),
        (
            Protocol::Responses,
            json!({"input":"hi"}),
            &["max_output_tokens"][..],
        ),
    ] {
        body["thinking_token_budget"] = json!(512);
        let request = parse(protocol, &body).unwrap().request;
        assert_eq!(request.max_tokens, u32::MAX);
        for field in fields {
            body[*field] = json!(1024);
            let explicit = parse(protocol, &body).unwrap().request;
            assert_eq!(explicit.max_tokens, 1024);
            body[*field] = Value::Null;
        }
    }
    assert!(parse(Protocol::Messages, &chat).is_err());
}

#[test]
fn tool_policy_is_explicit_and_portable() {
    for (protocol, mut body) in PROTOCOLS.into_iter().zip(fixtures()) {
        body["tool_choice"] = Value::Null;
        let parse = |body: &Value| Call::parse(protocol, body).map(|c| c.request);
        let request = parse(&body).unwrap();
        assert!(request.parallel_tool_calls && !request.constrained());
        if protocol == Protocol::Chat {
            body["tools"][0]["function"]["strict"] = true.into();
        } else {
            body["tools"][0]["strict"] = true.into();
        }
        assert!(parse(&body).unwrap().constrained());
        if protocol == Protocol::Chat {
            body["tools"][0]["function"]["strict"] = false.into();
        } else {
            body["tools"][0]["strict"] = false.into();
        }
        if protocol == Protocol::Messages {
            body["tool_choice"] = json!({"type":"auto","disable_parallel_tool_use":true});
        } else {
            body["parallel_tool_calls"] = false.into();
        }
        let request = parse(&body).unwrap();
        assert!(!request.parallel_tool_calls && request.constrained());
        body["tool_choice"] = "none".into();
        assert!(!parse(&body).unwrap().uses_tools());
    }
}

#[test]
fn sampling_profile_overrides_and_explicit_seed() {
    let mut body = json!({"messages":[{"role":"user","content":"hi"}]});
    let parse = |v: &Value, d: &Defaults| {
        Call::parse_with(Protocol::Chat, v, d).map(|call| call.request.sampling)
    };
    let mut q = Defaults::for_family(Family::Qwen4);
    let a = parse(&body, &q).unwrap();
    assert_eq!((a.temperature, a.top_k, a.top_p), (1., 20, 0.95));
    assert_ne!(parse(&body, &q).unwrap().seed, a.seed);
    let ink = parse(&body, &Defaults::for_family(Family::Inkling)).unwrap();
    assert_eq!((ink.temperature, ink.top_k, ink.top_p), (1., 0, 1.));
    q.set_sampling("temperature=0.55").unwrap();
    q.set_sampling("top_k=-1").unwrap();
    assert!(q.set_sampling("seed=42").is_err());
    body["seed"] = json!(-2);
    let b = parse(&body, &q).unwrap();
    assert_eq!((b.temperature, b.top_k, b.seed), (0.55, 0, u64::MAX - 1));
    body["temperature"] = json!(0);
    body["seed"] = json!(0);
    let c = parse(&body, &q).unwrap();
    assert_eq!((c.temperature, c.seed), (0., 0));
    body["temperature"] = json!(0.00001);
    body["seed"] = json!(-1);
    assert_eq!(parse(&body, &q).unwrap().temperature, 0.01);
    assert_ne!(
        parse(&body, &q).unwrap().seed,
        parse(&body, &q).unwrap().seed
    );
    body["seed"] = json!(2.25);
    assert!(parse(&body, &q).is_err());
    body["seed"] = json!(u64::MAX);
    assert_eq!(parse(&body, &q).unwrap().seed, u64::MAX);
    body["temperature"] = json!(2.01);
    assert!(parse(&body, &q).is_err());
}

#[test]
fn thinking_priority_history_and_display() {
    let mut defaults = Defaults::for_family(Family::Inkling);
    defaults.default_effort = Some(ReasoningEffort::Low);
    defaults.strict = StrictThinking::Auto;
    defaults.thinking_budget = Some(8);
    let mut body = fixtures()[0].clone();
    let parse =
        |v: &Value, d: &Defaults| Call::parse_with(Protocol::Chat, v, d).map(|call| call.request);
    let r = parse(&body, &defaults).unwrap();
    assert!(r.strict_thinking && r.constrained());
    assert_eq!(
        (r.reasoning_effort, r.thinking_budget),
        (Some(ReasoningEffort::Low), Some(8))
    );
    body["thinking_token_budget"] = json!(-1);
    body["reasoning_effort"] = json!("high");
    body["chat_template_kwargs"] =
        json!({"preserve_thinking":true,"reasoning_effort":"medium","mode":"short"});
    let r = parse(&body, &defaults).unwrap();
    assert_eq!(r.preserve_thinking, Some(true));
    assert_eq!(r.chat_template_kwargs["mode"], "short");
    assert_eq!(
        (r.reasoning_effort, r.thinking_budget),
        (Some(ReasoningEffort::Medium), None)
    );
    defaults.effort = Some(ReasoningEffort::None);
    assert_eq!(
        parse(&body, &defaults).unwrap().reasoning_effort,
        Some(ReasoningEffort::None)
    );
    body["thinking_token_budget"] = json!(0);
    assert_eq!(parse(&body, &defaults).unwrap().thinking_budget, Some(0));
    body["chat_template_kwargs"] = json!({"messages":[]});
    assert!(parse(&body, &defaults).is_err());
    defaults.effort = None;
    let mut body = fixtures()[2].clone();
    body["max_tokens"] = json!(2048);
    let messages =
        |v: &Value| Call::parse_with(Protocol::Messages, v, &defaults).map(|call| call.request);
    assert_eq!(
        messages(&body).unwrap().reasoning_effort,
        Some(ReasoningEffort::None)
    );
    body["thinking"] = json!({"type":"enabled","budget_tokens":512,"display":"omitted"});
    assert!(messages(&body).is_err());
    body["thinking"]["budget_tokens"] = 1024.into();
    body["context_management"] = json!({"edits":[{"type":"clear_thinking_20251015","keep":"all"}]});
    let r = messages(&body).unwrap();
    assert_eq!(
        (r.preserve_thinking, r.thinking_budget, r.omit_thinking),
        (Some(true), Some(1024), true)
    );
}

#[test]
fn incremental_tools_close_once_across_protocols() {
    for p in [Protocol::Chat, Protocol::Responses, Protocol::Messages] {
        for cut in [false, true] {
            let mut enc = Encoder::new(p, "local", false);
            let mut collector = Collector::default();
            let mut events = vec![
                Event::Start {
                    id: 1,
                    input_tokens: 5,
                },
                Event::ToolStart {
                    id: "call_1_0".into(),
                    name: "lookup".into(),
                },
            ];
            let mut parts = vec![r#"{"city":""#, "杭", "州"];
            if !cut {
                parts.push("\"}");
            }
            events.extend(parts.iter().map(|s| Event::ToolArguments {
                delta: s.to_string(),
            }));
            if !cut {
                events.push(Event::ToolCall {
                    call: ToolCall {
                        id: "call_1_0".into(),
                        name: "lookup".into(),
                        arguments: json!({"city":"杭州"}),
                    },
                });
            }
            events.push(Event::Done {
                reason: if cut {
                    FinishReason::Length
                } else {
                    FinishReason::ToolCalls
                },
                usage: Usage::default(),
                metrics: Metrics::default(),
                stop_sequence: None,
            });
            let mut chunks = vec![];
            for e in &events {
                if let Some(reply) = collector.push(e).unwrap() {
                    assert_eq!(reply.tool_calls.len(), usize::from(!cut));
                }
                let emitted = enc.push(e).unwrap();
                if matches!(e, Event::ToolArguments { .. }) {
                    assert_eq!(emitted.len(), 1);
                }
                chunks.extend(emitted);
            }
            let path = match p {
                Protocol::Chat => "/choices/0/delta/tool_calls/0/function/arguments",
                Protocol::Responses => "/delta",
                Protocol::Messages => "/delta/partial_json",
            };
            let actual: String = chunks
                .iter()
                .filter_map(|row| row.pointer(path)?.as_str())
                .collect();
            assert_eq!(actual, parts.concat());
            assert_eq!(serde_json::from_str::<Value>(&actual).is_ok(), !cut);
            let count = |name: &str| chunks.iter().filter(|row| row["type"] == name).count();
            if p == Protocol::Responses {
                assert_eq!(count("response.output_item.done"), 1);
                assert_eq!(
                    count("response.function_call_arguments.done"),
                    usize::from(!cut)
                );
                assert_eq!(
                    chunks.last().unwrap()["response"]["output"][0]["arguments"],
                    actual
                );
            } else if p == Protocol::Messages {
                assert_eq!(count("content_block_start"), 1);
                assert_eq!(count("content_block_stop"), 1);
            }
        }
    }
}

#[test]
fn tool_declarations_preserve_raw_fields_and_replace_across_messages() {
    let initial = json!({"type":"function","function":{"name":"lookup"}});
    let update = json!({"type":"function","function":{"name":"lookup","description":"Second","parameters":{"type":"object"},"strict":true}});
    let mut request = json!({"tools":[initial],"messages":[
        {"role":"developer","tools":[{"function":{"name":"weather"}}]},
        {"role":"user","content":"question"},
        {"role":"system","content":"new","tools":[update]},
        {"role":"user","content":"continue"}
    ]});
    let r = Call::parse(Protocol::Chat, &request).unwrap().request;
    assert_eq!(r.tools.len(), 2);
    assert_eq!(r.tools[0].description, "Second");
    assert!(r.tools[0].strict);
    assert_eq!(r.tool_declarations[0], (None, vec![initial.clone()]));
    assert_eq!(r.tool_declarations[1].1[0]["type"], "function");
    assert_eq!(r.tool_declarations[2], (Some(2), vec![update.clone()]));
    request["tools"] = json!([initial, update]);
    assert!(Call::parse(Protocol::Chat, &request).is_err());
}
