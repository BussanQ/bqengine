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
