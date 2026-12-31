//! Opt-in checks on a real local model. Run with BQ_TEST_MODEL set to the
//! first GGUF file and BQ_TEST_DRAFT to its matching DFlash2 directory.
#![cfg(target_os = "macos")]

use anyhow::{ensure, Result};
use bq_engine::{Config, Engine, Event, FinishReason, Kv, Request, Residency, Verification};
use serde_json::json;
use std::{
    env, thread,
    time::{Duration, Instant},
};

#[test]
#[ignore = "requires Metal 4 and local Qwen4 or Inkling weights"]
fn idle_restore_constraints_and_cancel() -> Result<()> {
    let mut config = Config::new(env::var("BQ_TEST_MODEL")?).with_draft(env::var("BQ_TEST_DRAFT")?);
    config.files.language_only = true;
    config.kv = Kv::Bf16;
    config.lanes = 2;
    config.context = 2048;
    config.exact_cached_states = true;
    config.verify = Verification::All;
    config.ple = Residency::Stream { bytes: 32 << 20 };
    config.idle_release = Some(Duration::from_millis(400));
    let engine = Engine::open(config)?;
    let mut request = Request::tokens((50..148).collect()).with_max_tokens(16);
    request.ignore_eos = true;
    let cold = engine.generate(request.clone())?;
    assert_eq!(cold.usage.cached_tokens, 0);
    let hot = engine.generate(request.clone())?;
    assert_eq!(hot.usage.cached_tokens, 96);
    let loaded = engine.status()?;
    let started = Instant::now();
    loop {
        thread::sleep(Duration::from_millis(100));
        let idle = engine.status()?;
        if idle.memory_bytes < loaded.memory_bytes / 2 {
            assert_eq!(idle.reused_tokens, 96);
            assert_eq!(idle.cache_bytes, 0);
            break;
        }
        ensure!(
            started.elapsed() < Duration::from_secs(10),
            "idle weights remained allocated"
        );
    }
    let resumed = engine.generate(request.clone())?;
    // A short transient prompt has no disk checkpoint. Reload cold,
    // then verify that a new prefix can still be cached and reused.
    assert_eq!(resumed.ids, cold.ids);
    assert_eq!(resumed.usage.cached_tokens, 0);
    assert_eq!(engine.status()?.reused_tokens, 96);
    let warmed = engine.generate(request.clone())?;
    assert_eq!((warmed.usage.cached_tokens, warmed.ids), (96, hot.ids));
    assert_eq!(engine.status()?.reused_tokens, 192);

    // 98 prompt rows and a 64-token answer end on either side of
    // page 160. Restore through the answer, including the draft ring.
    let mut turn = request.clone();
    turn.max_tokens = 64;
    let reply = engine.generate(turn)?;
    assert_eq!(reply.ids.len(), 64);
    let mut history: Vec<u32> = (50..148).collect();
    history.extend(reply.ids);
    history.extend([33, 34, 35, 36, 37]);
    let mut follow = Request::tokens(history).with_max_tokens(12);
    follow.ignore_eos = true;
    let reused = engine.generate(follow.clone())?;
    assert_eq!(reused.usage.cached_tokens, 160);
    assert_eq!(engine.generate(follow.clone())?.ids, reused.ids);
    follow.cache_salt = "separate-conversation".into();
    assert_eq!(engine.generate(follow)?.usage.cached_tokens, 0);

    // Extend an already restored prefix twice. Each new checkpoint must
    // carry forward the draft context from all earlier prefill commands.
    for (length, hit) in [(98, 0), (134, 96), (166, 128), (197, 160)] {
        let mut extension = Request::tokens((500..500 + length).collect())
            .with_max_tokens(if length == 197 { 16 } else { 1 });
        extension.ignore_eos = true;
        extension.cache_salt = "incremental".into();
        let reply = engine.generate(extension)?;
        assert_eq!(reply.usage.cached_tokens, hit);
    }

    // Related requests with different suffixes can share in-flight
    // prefill. Distinct suffixes prevent a subsequent reply cache hit.
    let related = |tail| {
        let mut ids: Vec<u32> = (500..899).collect();
        ids.push(tail);
        let mut request = Request::tokens(ids).with_max_tokens(4);
        request.ignore_eos = true;
        request.cache_salt = "siblings".into();
        request
    };
    let streams = [engine.stream(related(101))?, engine.stream(related(102))?];
    let mut usage = Vec::new();
    for stream in streams {
        for event in stream {
            if let Event::Done { usage: done, .. } = event? {
                usage.push(done.cached_tokens);
            }
        }
    }
    usage.sort_unstable();
    assert_eq!(usage, [0, 384]);

    let mut structured =
        Request::user("Return an object with answer equal to 17.").with_max_tokens(64);
    structured.thinking_budget = Some(0);
    structured.json_schema = Some(json!({
        "type":"object","required":["answer"],"additionalProperties":false,
        "properties":{"answer":{"type":"integer","enum":[17]}}
    }));
    let response = engine.generate(structured)?;
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&response.text)?,
        json!({"answer":17})
    );

    request.max_tokens = 512;
    let mut stream = engine.stream(request)?;
    let cancel = stream.cancellation();
    let mut terminated = false;
    for event in &mut stream {
        match event? {
            Event::Delta { .. } => cancel.cancel(),
            Event::Done { reason, .. } => {
                assert_eq!(reason, FinishReason::Cancelled);
                terminated = true;
            }
            _ => {}
        }
    }
    assert!(terminated);
    let status = engine.status()?;
    assert_eq!((status.cancelled, status.failed, status.active), (1, 0, 0));
    engine.shutdown()
}

#[test]
#[ignore = "requires Metal 4 and local Qwen4 or Inkling weights"]
fn foreground_preempts_and_replays_once() -> Result<()> {
    use bq_engine::Priority;
    let mut config = Config::new(env::var("BQ_TEST_MODEL")?).with_draft(env::var("BQ_TEST_DRAFT")?);
    config.files.language_only = true;
    config.kv = Kv::Bf16;
    config.lanes = 1;
    config.context = 2048;
    config.exact_cached_states = true;
    config.ple = Residency::Stream { bytes: 32 << 20 };
    let engine = Engine::open(config)?;
    let mut job = Request::tokens((50..148).collect()).with_max_tokens(128);
    job.priority = Priority::Background;
    job.ignore_eos = true;
    job.sampling.frequency_penalty = 0.05;
    let mut starts = 0;
    let mut ids = vec![];
    let mut foreground = false;
    let mut done = false;
    for e in engine.stream(job.clone())? {
        match e? {
            Event::Start { .. } => starts += 1,
            Event::Delta { ids: part, .. } => {
                ids.extend(part);
                if ids.len() >= 8 && !foreground {
                    let mut urgent = Request::tokens((800..845).collect()).with_max_tokens(4);
                    urgent.priority = Priority::Foreground;
                    urgent.ignore_eos = true;
                    assert_eq!(engine.generate(urgent)?.ids.len(), 4);
                    assert_eq!(engine.status()?.completed, 1);
                    foreground = true;
                }
            }
            Event::Done { reason, usage, .. } => {
                assert_eq!(reason, FinishReason::Length);
                assert_eq!(usage.output_tokens, 128);
                done = true;
            }
            _ => (),
        }
    }
    assert!(foreground && done);
    assert_eq!((starts, ids.len()), (1, 128));
    let stats = engine.status()?;
    assert_eq!(
        (stats.completed, stats.suspensions, stats.resumptions),
        (2, 1, 1)
    );
    assert!(stats.replayed_tokens > 0);

    // A suspended request can still be cancelled. Preserve its metrics
    // without bringing the lane or its KV back to the GPU.
    job.max_tokens = 384;
    let mut paused = engine.stream(job)?;
    let mut seen = 0;
    for event in &mut paused {
        if let Event::Delta { ids, .. } = event? {
            seen += ids.len();
            if seen >= 8 {
                break;
            }
        }
    }
    let mut urgent = Request::tokens((900..950).collect()).with_max_tokens(128);
    urgent.priority = Priority::Foreground;
    urgent.ignore_eos = true;
    let mut stream = engine.stream(urgent)?;
    for event in &mut stream {
        if let Event::Delta { .. } = event? {
            break;
        }
    }
    paused.cancel();
    let mut cancelled = false;
    for event in paused {
        match event? {
            Event::Delta { ids, .. } => seen += ids.len(),
            Event::Done {
                reason,
                metrics,
                usage,
                ..
            } => {
                assert_eq!(reason, FinishReason::Cancelled);
                assert_eq!(usage.output_tokens as usize, seen);
                assert!(metrics.verification_cycles > 0);
                cancelled = true;
            }
            _ => (),
        }
    }
    assert!(cancelled);
    for event in stream {
        event?;
    }
    let stats = engine.status()?;
    assert_eq!(
        (stats.suspensions, stats.resumptions, stats.cancelled),
        (2, 1, 1)
    );
    engine.shutdown()
}
