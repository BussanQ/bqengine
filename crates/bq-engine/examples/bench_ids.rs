//! Local benchmark adapter for the continuous-batching Engine. Each input line
//! is a JSON array of raw token requests. Stream events carry a lane index.
//! The caller times and validates them independently, outside the engine.
#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    use anyhow::{ensure, Context, Result};
    use bq_engine::{Activations, Config, Engine, Kv, Request, Residency, Verification};
    use serde_json::{json, Value};
    use std::io::{self, BufRead, Write};
    fn send(v: Value) -> Result<()> {
        let bytes = serde_json::to_vec(&v)?;
        let mut out = io::stdout().lock();
        out.write_all(&bytes)?;
        out.write_all(b"\n")?;
        out.flush()?;
        Ok(())
    }
    let mut args = std::env::args().skip(1);
    let mut arg = || {
        args.next()
            .context("expected MODEL DRAFT CONTEXT MEMORY_MIB LANES auto|all")
    };
    let mut cfg = Config::new(arg()?).with_draft(arg()?);
    // compare_v1 also disables the SSD cache on the reference server.
    cfg.disk_bytes = 0;
    cfg.context = arg()?.parse()?;
    cfg.memory_bytes = arg()?
        .parse::<u64>()?
        .checked_mul(1 << 20)
        .context("invalid budget")?;
    cfg.lanes = arg()?.parse()?;
    cfg.verify = match arg()?.as_str() {
        "auto" => Verification::Auto,
        "all" => Verification::All,
        _ => anyhow::bail!("invalid verification policy"),
    };
    cfg.ple = Residency::Stream { bytes: 32 << 20 };
    cfg.kv = Kv::Bf16;
    cfg.exact_cached_states = true;
    cfg.activations = Activations::Off;
    for flag in args {
        match flag.as_str() {
            "--no-ple" => cfg.ple = Residency::Auto,
            "--compact-states" => cfg.exact_cached_states = false,
            "--bf16-state" => cfg.bf16_state = true,
            "--kv-int8" => cfg.kv = Kv::Int8,
            "--kv-nvfp4" => cfg.kv = Kv::Nvfp4,
            "--force-spill" => {
                cfg.disk_bytes = 2 << 30;
                cfg.force_spill = true;
            }
            other => anyhow::bail!("unexpected benchmark flag {other}"),
        }
    }
    cfg.files.language_only = true;
    let lanes = cfg.lanes as usize;
    let engine = Engine::open(cfg)?;
    send(json!({"ready":engine.status()?}))?;
    for line in io::stdin().lock().lines() {
        let mut jobs: Vec<Value> = serde_json::from_str(&line?)?;
        if jobs.is_empty() {
            send(json!({"status":engine.status()?}))?;
            continue;
        }
        ensure!(jobs.len() <= lanes, "too many requests");
        let streams = jobs
            .iter_mut()
            .map(|v| {
                let mut req = Request::tokens(serde_json::from_value(v["ids"].take())?);
                req.max_tokens = serde_json::from_value(v["max_tokens"].take())?;
                req.sampling = serde_json::from_value(v["sampling"].take())?;
                req.cache_salt = serde_json::from_value(v["salt"].take())?;
                engine.stream(req)
            })
            .collect::<Result<Vec<_>>>()?;
        let respond = |(index, stream): (usize, bq_engine::Stream)| -> Result<()> {
            for event in stream {
                send(json!({"index":index,"event":event?}))?;
            }
            Ok(())
        };
        if streams.len() == 1 {
            respond((0, streams.into_iter().next().unwrap()))?;
        } else {
            std::thread::scope(|scope| -> Result<()> {
                let handles = streams
                    .into_iter()
                    .enumerate()
                    .map(|s| scope.spawn(move || respond(s)))
                    .collect::<Vec<_>>();
                for h in handles {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("stream reader failed"))??;
                }
                Ok(())
            })?;
        }
    }
    engine.shutdown()
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("Apple Silicon with Metal required");
    std::process::exit(1);
}
