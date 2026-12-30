//! Single-owner execution loop. All events cross the bridge after the native
//! command has returned. Never call back into an active GPU scheduler.
use super::*;
use crate::{decode::Decoder, engine::Pending};
use anyhow::{anyhow, bail, ensure, Context, Result};
use bq_hub::Assembly;
use bq_models::{Options, Runtime, Signal, SignalKind, Wake};
use bq_scheduler::{Backend, Submission, Update};
use bq_tokenizer::Codec;
use std::{
    collections::HashMap,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

struct Lane {
    since: Instant,
    decoder: Decoder,
    input: u32,
    metrics: Metrics,
    cached: u32,
    stopped: bool,
}

type Handle = cxx::UniquePtr<Runtime>;
pub(crate) struct Graph {
    runtime: Handle,
    options: Options,
    codec: Arc<Codec>,
    context: u32,
    lanes: HashMap<u64, Lane>,
    started: Vec<Update>,
    // Last field so all mapping and I/O handles die before temporary links.
    assembly: Assembly,
}

fn start(options: &Options) -> Result<Handle> {
    let graph = bq_models::open(options, Box::new(Wake(thread::current())))?;
    ensure!(!graph.is_null(), "runtime initialization failed");
    Ok(graph)
}

fn elapsed(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

impl Graph {
    pub fn open(assembly: Assembly, options: Options, codec: Arc<Codec>) -> Result<Self> {
        let runtime = start(&options)?;
        let context = runtime.counters()?.context;
        ensure!(context > 0, "empty context after admission");
        Ok(Self {
            runtime,
            options,
            codec,
            context,
            lanes: HashMap::new(),
            started: vec![],
            assembly,
        })
    }
    pub fn context(&self) -> u32 {
        self.context
    }

    fn handle(&mut self, s: Signal, out: &mut Vec<Update>) -> Result<()> {
        let id = s.id;
        let Some(lane) = self.lanes.get_mut(&id) else {
            return Ok(());
        };
        match s.kind {
            SignalKind::Start => {
                lane.cached = s.count.min(lane.input);
                lane.metrics.disk_cached_tokens = s.disk.min(lane.input);
                lane.metrics.queue_ms = elapsed(lane.since);
            }
            SignalKind::Progress => out.push((id, Ok(Event::Progress { processed: s.count }))),
            SignalKind::Tokens => {
                if lane.metrics.first_token_ms.is_none() {
                    lane.metrics.first_token_ms = Some(elapsed(lane.since));
                }
                for event in lane.decoder.tokens(&s.tokens, &self.codec)? {
                    out.push((id, Ok(event)));
                }
                if lane.decoder.matched && !lane.stopped {
                    self.runtime.pin_mut().cancel(id, true)?;
                    lane.stopped = true;
                }
            }
            SignalKind::Mask => {
                if !lane.stopped {
                    let masks = lane
                        .decoder
                        .constraint
                        .as_mut()
                        .context("mask requested for free text")?
                        .masks(&s.tokens, &s.parents)?;
                    self.runtime
                        .pin_mut()
                        .supply(id, &masks.words, &masks.forced)?;
                }
            }
            SignalKind::Done => {
                let mut reason = match s.reason {
                    0 => FinishReason::Stop,
                    1 => FinishReason::Length,
                    2 => FinishReason::Cancelled,
                    _ => bail!("unknown completion reason"),
                };
                let (tail, stop_sequence) = lane.decoder.finish(id, &mut reason)?;
                out.extend(tail.into_iter().map(|event| (id, Ok(event))));
                let mut metrics = lane.metrics;
                metrics.elapsed_ms = elapsed(lane.since);
                metrics.draft_tokens = s.drafted;
                metrics.accepted_draft_tokens = s.accepted;
                metrics.verification_cycles = s.cycles;
                metrics.draft_acceptance =
                    (s.drafted > 0).then(|| f64::from(s.accepted) / f64::from(s.drafted));
                let usage = Usage {
                    input_tokens: lane.input,
                    output_tokens: lane.decoder.tokens,
                    cached_tokens: lane.cached.saturating_add(s.deduplicated).min(lane.input),
                    reasoning_tokens: lane.decoder.reasoning_tokens,
                };
                out.push((
                    id,
                    Ok(Event::Done {
                        reason,
                        usage,
                        metrics,
                        stop_sequence,
                    }),
                ));
                self.lanes.remove(&id);
            }
            SignalKind::Error => {
                self.lanes.remove(&id);
                out.push((id, Err(anyhow!(s.message))));
            }
            _ => bail!("unknown runtime signal"),
        }
        Ok(())
    }

    fn settle(&mut self) -> Result<()> {
        let until = Instant::now() + Duration::from_secs(60);
        while !self.runtime.idle() || !self.runtime.pin_mut().flush()? {
            ensure!(
                Instant::now() < until,
                "timed out draining GPU commands and cache transfers"
            );
            let delay = self.runtime.pin_mut().tick()?;
            let _ = self.runtime.pin_mut().drain()?;
            if delay > 0. {
                thread::park_timeout(Duration::from_millis(5));
            }
        }
        Ok(())
    }
}

impl Backend<Pending> for Graph {
    fn submit(&mut self, request: Submission<Pending>) -> Result<()> {
        let Submission {
            id,
            job: Pending { mut job, decoder },
            since,
            deadline,
        } = request;
        job.id = id;
        if let Some(end) = deadline {
            job.deadline_ms = end.saturating_duration_since(Instant::now()).as_secs_f64() * 1e3;
            ensure!(job.deadline_ms > 0., "request deadline exceeded");
        }
        self.runtime.pin_mut().submit(&job)?;
        self.started.push((
            id,
            Ok(Event::Start {
                id,
                input_tokens: job.prompt.len() as u32,
            }),
        ));
        self.lanes.insert(
            id,
            Lane {
                since,
                decoder,
                input: job.prompt.len() as u32,
                metrics: Metrics::default(),
                cached: 0,
                stopped: false,
            },
        );
        Ok(())
    }
    fn cancel(&mut self, id: u64) -> Result<()> {
        if let Some(lane) = self.lanes.get_mut(&id) {
            lane.stopped = true;
            self.runtime.pin_mut().cancel(id, false)?;
        }
        Ok(())
    }
    fn tick(&mut self, out: &mut Vec<Update>) -> Result<Duration> {
        // Report acceptance before any tokens, including queued cancellations.
        out.append(&mut self.started);
        let delay = self.runtime.pin_mut().tick()?;
        let events = self.runtime.pin_mut().drain()?;
        let wake = !events.is_empty();
        for signal in events {
            let id = signal.id;
            if let Err(error) = self.handle(signal, out) {
                self.lanes.remove(&id);
                self.runtime.pin_mut().cancel(id, false)?;
                out.push((id, Err(error)));
            }
        }
        Ok(if wake {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(delay / 1000.)
        })
    }
    fn status(&mut self) -> Result<Status> {
        let s = self.runtime.counters()?;
        Ok(Status {
            model: self.assembly.family.name().into(),
            family: self.assembly.family.name().into(),
            context: s.context,
            vocabulary: self.codec.vocab_size() as u32,
            lanes: s.lanes,
            active: s.active as usize,
            queued: 0,
            submitted: s.submitted,
            completed: s.completed,
            cancelled: s.cancelled,
            failed: s.failed,
            timeouts: s.timeouts,
            cache_hits: s.hits,
            reused_tokens: s.reused,
            reused_disk_tokens: s.disk_tokens,
            memory_bytes: s.memory,
            memory_budget: s.budget,
            peak_memory_bytes: s.peak,
            ple_hits: s.ple_hits,
            ple_reads: s.ple_reads,
            expert_hits: s.expert_hits,
            expert_reads: s.expert_reads,
            cache_bytes: s.cache,
            cache_disk_bytes: s.disk,
            memory_pressure: s.pressure,
            prefill_batches: s.prefill,
            decode_batches: s.decode,
            max_batch_width: s.width,
            closed: false,
        })
    }
    fn clear(&mut self) -> Result<()> {
        ensure!(
            self.lanes.is_empty(),
            "cache still contains active requests"
        );
        self.settle()?;
        // The persistent tier holds its lock as long as the graph is alive.
        // Close it before removing its own records. Keep the same context on reopen.
        let close = self.runtime.pin_mut().close(true);
        self.options.context = self.context;
        self.runtime = start(&self.options)?;
        close?;
        Ok(())
    }
    fn shutdown(&mut self) -> Result<()> {
        for &id in self.lanes.keys() {
            self.runtime.pin_mut().cancel(id, false)?;
        }
        self.settle()?;
        self.runtime.pin_mut().close(false)?;
        Ok(())
    }
}
