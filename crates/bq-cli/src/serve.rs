//! HTTP transport for a single shared model. The response owns the engine
//! stream, so dropping the HTTP body also cancels incomplete generation.
use crate::request::{EngineArgs, Generation};
use anyhow::{ensure, Context, Result};
use axum::{
    extract::{rejection::JsonRejection, DefaultBodyLimit, Request, State},
    http::{header::AUTHORIZATION, HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{
        sse::{Event, KeepAlive},
        IntoResponse, Response, Sse,
    },
    routing::{get, post},
    Extension, Json, Router,
};
use bq_api::{Call, Encoder, Protocol};
use bq_engine::{Collector, Engine, Stream};
use clap::Args;
use serde_json::{json, Value};
use std::{convert::Infallible, future::IntoFuture, sync::Arc, time::Duration};
use subtle::ConstantTimeEq;
use tokio::{
    net::TcpListener,
    signal::unix::{signal, SignalKind},
};

#[derive(Args)]
pub struct Serve {
    #[command(flatten)]
    engine: EngineArgs,
    #[command(flatten)]
    generation: Generation,
    /// 监听地址，默认仅本机可访问
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// 监听端口，0 表示由系统分配
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// 对外公布的模型 ID，默认使用引擎模型名
    #[arg(long, alias = "served-model-name", value_parser = clap::builder::NonEmptyStringValueParser::new())]
    model_name: Option<String>,
    /// 可选访问密钥，支持 Bearer 和 x-api-key
    #[arg(long, env = "BQENGINE_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
}

#[derive(Clone)]
struct App {
    engine: Engine,
    model: Arc<str>,
    defaults: Arc<bq_api::Defaults>,
}

#[tokio::main]
pub async fn run(args: Serve) -> Result<()> {
    if let Some(key) = &args.api_key {
        ensure!(
            !key.is_empty() && key.bytes().all(|b| b.is_ascii_graphic()),
            "API key must be non-empty printable ASCII without spaces"
        );
    }
    let config = args.engine.config()?;
    let listener = TcpListener::bind((args.host.as_str(), args.port))
        .await
        .with_context(|| format!("cannot listen on {}:{}", args.host, args.port))?;
    let addr = listener.local_addr()?;
    if !addr.ip().is_loopback() && args.api_key.is_none() {
        eprintln!("警告：服务在非回环地址开放且未启用认证。请仅在可信网络使用。");
    }
    let (engine, defaults) = tokio::task::spawn_blocking(move || -> Result<_> {
        let (model, defaults) = args.generation.prepare(config)?;
        Ok((model.load()?, defaults))
    })
    .await??;
    let model = args.model_name.unwrap_or_else(|| engine.name().into());
    let app = App {
        engine: engine.clone(),
        defaults: Arc::new(defaults),
        model: model.into(),
    };
    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut terminate = signal(SignalKind::terminate())?;
    eprintln!(
        "BQEngine listening on http://{addr} (model={}, context={})",
        app.model,
        engine.context()
    );
    // Limit draining time so a stalled HTTP client cannot hold the GPU forever.
    let (stopping, stopped) = tokio::sync::oneshot::channel();
    let server = axum::serve(listener, router(app, args.api_key))
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = interrupt.recv() => {},
                _ = terminate.recv() => {},
            }
            let _ = stopping.send(());
        })
        .into_future();
    tokio::pin!(server);
    let result = tokio::select! {
        result = &mut server => result,
        _ = stopped => match tokio::time::timeout(Duration::from_secs(10), server).await {
            Ok(result) => result,
            Err(_) => {
                eprintln!("关闭服务等待超时，取消剩余请求");
                Ok(())
            }
        }
    };
    engine.shutdown_async().await?;
    Ok(result?)
}

fn router(app: App, api_key: Option<String>) -> Router {
    let mut routes = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models));
    for (path, protocol) in [
        ("/v1/chat/completions", Protocol::Chat),
        ("/v1/responses", Protocol::Responses),
        ("/v1/messages", Protocol::Messages),
    ] {
        routes = routes.route(path, post(infer).layer(Extension(protocol)));
    }
    if let Some(key) = api_key {
        routes = routes.route_layer(middleware::from_fn_with_state(
            Arc::<str>::from(key),
            authorize,
        ));
    }
    routes
        .layer(DefaultBodyLimit::max(128 << 20))
        .with_state(app)
}

fn authorized(headers: &HeaderMap, key: &str) -> bool {
    let bearer = headers
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, token)| token.as_bytes());
    let api_key = headers.get("x-api-key").map(|h| h.as_bytes());
    [bearer, api_key]
        .into_iter()
        .flatten()
        .any(|value| bool::from(key.as_bytes().ct_eq(value)))
}

async fn authorize(State(key): State<Arc<str>>, req: Request, next: Next) -> Response {
    if authorized(req.headers(), &key) {
        next.run(req).await
    } else {
        let protocol = req.uri().path().parse().unwrap_or(Protocol::Chat);
        error(protocol, StatusCode::UNAUTHORIZED, "invalid API key")
    }
}

async fn health(State(app): State<App>) -> Response {
    match app.engine.status_async().await {
        Ok(s) if !s.closed => Json(json!({
            "status":"ok", "model":&*app.model, "active":s.active, "queued":s.queued,
            "completed":s.completed, "cancelled":s.cancelled, "context":s.context,
            "lanes":s.lanes, "max_batch_width":s.max_batch_width,
            "suspensions":s.suspensions,"resumptions":s.resumptions,"replayed_tokens":s.replayed_tokens,
            "tokenizer_prefix_tokens":s.tokenizer_prefix_tokens,"reused_turn_tokens":s.reused_turn_tokens,
            "cache_hits":s.cache_hits, "cache_bytes":s.cache_bytes,
            "cache_disk_bytes":s.cache_disk_bytes, "cache_disk_limit":s.cache_disk_limit
        }))
        .into_response(),
        _ => error(
            Protocol::Chat,
            StatusCode::SERVICE_UNAVAILABLE,
            "engine unavailable",
        ),
    }
}

async fn models(State(app): State<App>) -> Json<Value> {
    Json(json!({"object":"list","data":[
        {"id": &*app.model, "object":"model", "created":0, "owned_by":"bqengine",
         "max_model_len":app.engine.context(),"context_length":app.engine.context()}
    ]}))
}

fn error_body(protocol: Protocol, status: StatusCode, message: &str) -> Value {
    let kind = match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::NOT_FOUND if protocol == Protocol::Messages => "not_found_error",
        StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::GATEWAY_TIMEOUT => "timeout_error",
        _ if status.is_server_error() => "api_error",
        _ => "invalid_request_error",
    };
    if protocol == Protocol::Messages {
        json!({"type":"error", "error":{"type":kind,"message":message}})
    } else {
        let code = if status == StatusCode::NOT_FOUND {
            "model_not_found"
        } else {
            kind
        };
        json!({"error":{"type":kind,"message":message,"param":null,"code":code}})
    }
}

fn error(protocol: Protocol, status: StatusCode, message: &str) -> Response {
    (status, Json(error_body(protocol, status, message))).into_response()
}

fn engine_error(protocol: Protocol, err: anyhow::Error, preparing: bool) -> Response {
    let message = err.to_string();
    let status = match message.as_str() {
        "request queue full"
        | "engine control queue full"
        | "input memory budget exhausted"
        | "prepared input exceeds memory budget" => StatusCode::TOO_MANY_REQUESTS,
        "engine is shut down" | "model worker stopped" => StatusCode::SERVICE_UNAVAILABLE,
        _ if message.starts_with("request deadline exceeded") => StatusCode::GATEWAY_TIMEOUT,
        _ if preparing => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    if status == StatusCode::INTERNAL_SERVER_ERROR {
        eprintln!("generation failed: {err:#}");
        return error(protocol, status, "generation failed");
    }
    error(protocol, status, &message)
}

async fn infer(
    State(app): State<App>,
    Extension(protocol): Extension<Protocol>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Json(value) = match body {
        Ok(body) => body,
        Err(e) => return error(protocol, e.status(), &e.body_text()),
    };
    // Template rendering, inline media and grammar setup may block. Admit
    // the job before sending SSE headers so invalid requests get HTTP errors.
    let submission = tokio::task::spawn_blocking(move || {
        let call = Call::parse_with(protocol, &value, &app.defaults)?;
        if call.model.as_deref().is_some_and(|id| id != &*app.model) {
            return Ok(None);
        }
        let stream = app.engine.stream(call.request)?;
        Ok(Some((stream, call.stream, call.include_usage, app.model)))
    })
    .await;
    let (mut stream, streaming, usage, model) = match submission {
        Ok(Ok(Some(job))) => job,
        Ok(Ok(None)) => return error(protocol, StatusCode::NOT_FOUND, "unknown model"),
        Ok(Err(err)) => return engine_error(protocol, err, true),
        Err(_) => {
            return error(
                protocol,
                StatusCode::INTERNAL_SERVER_ERROR,
                "request preparation failed",
            )
        }
    };
    if streaming {
        return sse(protocol, Encoder::new(protocol, &model, usage), stream);
    }
    let mut collector = Collector::default();
    while let Some(event) = stream.recv().await {
        match event.and_then(|ev| collector.push(&ev)) {
            Ok(Some(reply)) => return Json(protocol.response(&reply, &model)).into_response(),
            Ok(None) => {}
            Err(err) => return engine_error(protocol, err, false),
        }
    }
    error(
        protocol,
        StatusCode::INTERNAL_SERVER_ERROR,
        "missing completion",
    )
}

fn frame(protocol: Protocol, value: Value) -> Event {
    let mut event = Event::default();
    if protocol != Protocol::Chat {
        if let Some(kind) = value["type"].as_str() {
            event = event.event(kind);
        }
    }
    event.data(value.to_string())
}

fn sse(protocol: Protocol, mut encoder: Encoder, mut stream: Stream) -> Response {
    let events = async_stream::stream! {
        while let Some(event) = stream.recv().await {
            match event.and_then(|ev| encoder.push(&ev)) {
                Ok(values) => for value in values {
                    yield Ok::<_, Infallible>(frame(protocol, value));
                },
                Err(e) => {
                    eprintln!("stream failed: {e:#}");
                    let mut body = error_body(protocol, StatusCode::INTERNAL_SERVER_ERROR, "generation failed");
                    if protocol == Protocol::Responses {
                        body = json!({"type":"error","code":"server_error","message":"generation failed","param":null});
                    }
                    yield Ok(frame(protocol, body));
                    return;
                }
            }
        }
        if protocol == Protocol::Chat {
            yield Ok(Event::default().data("[DONE]"));
        }
    };
    let mut response = Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response();
    response
        .headers_mut()
        .insert("x-accel-buffering", "no".parse().unwrap());
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Command};
    use clap::Parser;

    #[test]
    fn serve_shares_engine_settings_but_not_stdin_options() {
        let parse = |args: &str| Cli::try_parse_from(args.split_whitespace());
        let cli = parse("bqengine serve --model m --draft d --lanes 2 --max-context 4096").unwrap();
        let Command::Serve(args) = cli.command else {
            panic!()
        };
        assert_eq!((args.host.as_str(), args.port), ("127.0.0.1", 8080));
        let config = args.engine.config().unwrap();
        assert_eq!((config.lanes, config.context), (2, 4096));
        assert!(parse("bqengine serve --model m --batch").is_err());
        assert!(parse("bqengine serve --model m --lanes 0").is_err());
        assert!(parse("bqengine serve --model m --port 65536").is_err());
        assert!(parse("bqengine request --model m --batch --stats").is_ok());
    }

    #[test]
    fn generation_defaults_for_request_and_serve() {
        let parse = |args: &str| Cli::try_parse_from(args.split_whitespace());
        for command in ["request", "serve"] {
            let cli=parse(&format!("bqengine {command} --model m --sampling-default top_k=-1 --sampling-default temperature=0 --strict-thinking --default-reasoning-effort low --thinking-token-budget 0 --thinking-end-text </think>")).unwrap();
            if let Command::Serve(s) = cli.command {
                let defaults = s.generation.defaults(bq_engine::Family::Qwen4).unwrap();
                assert_eq!(
                    (defaults.sampling.temperature, defaults.sampling.top_k),
                    (0., 0)
                );
                assert_eq!(
                    (defaults.strict, defaults.thinking_budget),
                    (bq_api::StrictThinking::On, Some(0))
                );
            }
            for flags in [
                "--reasoning-effort low --default-reasoning-effort high",
                "--sampling-default temperature=-1",
                "--sampling-default bad=0",
                "--thinking-end-text missing",
                "--strict-thinking never",
            ] {
                assert!(parse(&format!("bqengine {command} --model m {flags}")).is_err());
            }
        }
    }

    #[test]
    fn automatic_cache_is_distinct_from_off() {
        for (options, disk) in [
            ("", bq_engine::AUTO_DISK_BYTES),
            ("--ssd-mib 0", 0),
            ("--ssd-mib 512", 512 << 20),
        ] {
            let cli = Cli::try_parse_from(
                format!("bqengine serve --model m {options}").split_whitespace(),
            )
            .unwrap();
            let Command::Serve(args) = cli.command else {
                panic!()
            };
            let config = args.engine.config().unwrap();
            assert_eq!(
                (config.context, config.lanes, config.disk_bytes),
                (0, 4, disk)
            );
        }
    }

    #[test]
    fn authenticate_both_header_formats() {
        let mut headers = HeaderMap::new();
        assert!(!authorized(&headers, "secret"));
        headers.insert(AUTHORIZATION, "Basic secret".parse().unwrap());
        assert!(!authorized(&headers, "secret"));
        headers.insert(AUTHORIZATION, "bearer secret".parse().unwrap());
        assert!(authorized(&headers, "secret"));
        assert!(!authorized(&headers, "Secret"));
        headers.remove(AUTHORIZATION);
        headers.insert("x-api-key", "secret".parse().unwrap());
        assert!(authorized(&headers, "secret"));
    }

    #[tokio::test]
    async fn event_names_and_json_framing() {
        for protocol in [Protocol::Chat, Protocol::Responses, Protocol::Messages] {
            let value = json!({"type":"example","delta":"a\n\nb"});
            let expected = if protocol == Protocol::Chat {
                ""
            } else {
                "event: example\n"
            };
            let event = frame(protocol, value.clone());
            let body = Sse::new(async_stream::stream! { yield Ok::<_, Infallible>(event); })
                .into_response()
                .into_body();
            let bytes = axum::body::to_bytes(body, 1024).await.unwrap();
            assert_eq!(bytes, format!("{expected}data: {value}\n\n"));
        }
    }
}
