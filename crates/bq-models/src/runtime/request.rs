// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 model/Thinking and model/Runtime.
//! Only the verified prefix of a tree becomes part of the request. Its
//! last sampled token is the next anchor and has no KV row yet.
use super::lookup::Lookup;
use crate::{
    descriptor::Layout,
    ops::{Cutoff, Policy},
    state::{State, VERIFY},
    Job, Signal, SignalKind,
};
use anyhow::{ensure, Context, Result};
use std::time::{Duration, Instant};
const NONE: u32 = u32::MAX;

// Only the CPU decoding state and the optional vision embeddings survive
// suspension. The KV pages, speculative work and reply capture are released.
// job.prompt already contains the selected IDs, including the pending anchor.
struct Continuation {
    images: Vec<crate::gpu::Buf>,
    grammar: Vec<u32>,
    masks: Vec<u32>,
    forced: Vec<u32>,
    penalties: Option<Vec<u32>>,
    thinking: Option<Thinking>,
    lookup: Lookup,
    emitted: usize,
    drafted: u32,
    accepted: u32,
    cycles: u32,
    dedup: usize,
    progress: usize,
}

pub(super) struct Request {
    pub priority: super::scheduler::Priority,
    pub resources: super::scheduler::Wait,
    resume: Option<Box<Continuation>>,
    pub blocked_by: Option<u64>,
    pub job: Job,
    pub input: usize,
    pub deadline: Option<Instant>,
    pub cancelled: Option<u8>,
    pub enqueued: Instant,
    pub waiter: Option<(u64, usize)>,
}

impl Request {
    pub fn new(job: Job, shape: Layout, context: usize) -> Result<Self> {
        let input = job.prompt.len();
        ensure!(
            input > 0 && job.max_tokens > 0 && input + job.max_tokens as usize <= context,
            "invalid request length"
        );
        ensure!(
            job.prompt.iter().all(|&t| (t as usize) < shape.tokens()),
            "token outside model vocabulary"
        );
        ensure!(
            job.priority <= 2 && job.head as usize + job.tail as usize <= input,
            "invalid prompt spans or priority"
        );
        ensure!(
            job.deadline_ms >= 0. && job.deadline_ms.is_finite(),
            "invalid deadline"
        );
        bq_core::Sampling {
            temperature: job.temperature,
            top_k: job.top_k,
            top_p: job.top_p,
            min_p: job.min_p,
            presence_penalty: job.presence,
            frequency_penalty: job.frequency,
            repetition_penalty: job.repetition,
            seed: job.seed,
        }
        .validate()?;
        ensure!(
            !job.constrained || !job.ignore_eos,
            "invalid grammar settings"
        );
        ensure!(
            !job.thinking_returns || !job.thinking_start.is_empty(),
            "missing thinking start marker"
        );
        ensure!(
            !job.thinking_header
                || (job.thinking_returns && (2..=8).contains(&job.thinking_start.len())),
            "invalid thinking header"
        );
        ensure!(
            job.thinking_start
                .iter()
                .chain(&job.thinking_end)
                .all(|&t| (t as usize) < shape.tokens()),
            "invalid thinking token"
        );
        let enqueued = Instant::now();
        let deadline = if job.deadline_ms > 0. {
            Some(
                enqueued
                    .checked_add(Duration::try_from_secs_f64(job.deadline_ms * 0.001)?)
                    .context("deadline overflow")?,
            )
        } else {
            None
        };
        Ok(Self {
            priority: super::scheduler::Priority::new(job.priority),
            resources: Default::default(),
            job,
            input,
            deadline,
            enqueued,
            waiter: None,
            resume: None,
            blocked_by: None,
            cancelled: None,
        })
    }

    pub fn resuming(&self) -> bool {
        self.resume.is_some()
    }
    pub fn prefill_end(&self) -> usize {
        self.input.max(self.job.prompt.len() - 1)
    }
    pub fn cancelled_signal(&self, reason: u8) -> Signal {
        let mut signal = self.signal(SignalKind::Done);
        signal.reason = reason;
        if let Some(r) = &self.resume {
            signal.count = r.emitted as u32;
            signal.drafted = r.drafted;
            signal.accepted = r.accepted;
            signal.cycles = r.cycles;
            signal.deduplicated = r.dedup as u32;
        }
        signal
    }
    pub fn expired(&self) -> bool {
        self.deadline.is_some_and(|end| Instant::now() >= end)
    }
    pub fn signal(&self, kind: SignalKind) -> Signal {
        Signal {
            id: self.job.id,
            kind,
            ..Default::default()
        }
    }
}

#[derive(Clone, Copy)]
struct Thinking {
    open: bool,
    left: usize,
    start: usize,
    end: usize,
}

impl Thinking {
    fn new(job: &Job) -> Option<Self> {
        if job.thinking_end.is_empty() {
            return None;
        }
        let open = job.thinking_start.is_empty()
            || if job.thinking_header {
                job.prompt.ends_with(&job.thinking_start)
            } else {
                job.prompt.last() == job.thinking_start.last()
            };
        Some(Self {
            open,
            left: job.budget as usize,
            start: 0,
            end: 0,
        })
    }
    fn advance(&mut self, j: &Job, id: u32) -> Result<bool> {
        if !self.open {
            if j.thinking_returns {
                self.open = if j.thinking_header {
                    j.prompt.ends_with(&j.thinking_start)
                } else {
                    j.thinking_start.last() == Some(&id)
                };
            } else if j.thinking_start.get(self.start) == Some(&id) {
                self.start += 1;
                self.open = self.start == j.thinking_start.len();
            } else {
                return Ok(false);
            }
        } else if j.thinking_end.last() == Some(&id) || id == j.also_ends {
            if !j.thinking_returns {
                return Ok(false);
            }
            self.open = false;
            self.end = 0;
        } else if self.left > 0 {
            self.left -= 1;
        } else if j.thinking_end.get(self.end) == Some(&id) {
            self.end += 1;
        } else {
            // A token mask may still be finishing a UTF-8 character.
            ensure!(j.constrained && self.end == 0, "thinking budget exceeded");
        }
        Ok(true)
    }
}

#[derive(Default)]
pub(super) struct PromptSpace {
    pub checkpoint: bool,
    reclaiming: bool,
}

impl PromptSpace {
    /// A command can save one state. If the prompt has already needed
    /// eviction, finish at the next recovery point before extending it.
    /// Evicting a long entry can return many pages at once. Those extra
    /// pages must not change how a later part of this prompt is split.
    fn rows(
        &mut self,
        chunk: std::ops::Range<usize>,
        marks: &std::collections::VecDeque<usize>,
        growth: usize,
        capture: usize,
        free: usize,
    ) -> usize {
        self.reclaiming |= growth > free;
        let Some(&mark) = marks.front().filter(|&&m| m <= chunk.end) else {
            return chunk.len();
        };
        self.reclaiming |= growth + capture > free;
        if marks.get(1).is_some_and(|&m| m <= chunk.end) || (self.checkpoint && self.reclaiming) {
            mark - chunk.start
        } else {
            chunk.len()
        }
    }
}

pub(super) struct Lane {
    pub spill: bool,
    pub prefill_end: usize,
    pub replaying: bool,
    pub progress: usize,
    pub req: Request,
    pub state: State,
    pub images: Vec<crate::gpu::Buf>,
    pub pos: usize,
    pub marks: std::collections::VecDeque<usize>,
    pub restore: bool,
    pub prompt_space: PromptSpace,
    pub reply: super::reply::Reply,
    pub dedup: usize,
    pub masks: Vec<u32>,
    pub awaiting: usize,
    pub forced: Vec<u32>,
    pub grammar: Vec<u32>,
    pub lookup: Lookup,
    pub chances: Option<super::budget::Chances>,
    pub drafted: u32,
    pub accepted: u32,
    pub cycles: u32,
    pub emitted: usize,
    pub finished: Option<u8>,
    pub error: Option<String>,
    penalties: Option<Vec<u32>>,
    thinking: Option<Thinking>,
}

impl Lane {
    pub fn new(mut req: Request, state: State, pos: usize) -> Self {
        let prefill_end = req.prefill_end();
        let replaying = req.job.prompt.len() > req.input;
        let marks = if replaying {
            Default::default()
        } else {
            super::cache::boundaries(&req, pos)
        };
        let resume = req.resume.take();
        req.blocked_by = None;
        let j = &req.job;
        let mut penalties = None;
        if resume.is_none() && (j.repetition != 1. || j.frequency != 0. || j.presence != 0.) {
            let mut counts = vec![0u32; state.geom.model.vocab];
            if j.repetition != 1. {
                for &id in &j.prompt {
                    counts[id as usize] = 1 << 31;
                }
            }
            penalties = Some(counts);
        }
        let thinking = Thinking::new(j);
        let mut lane = Self {
            prefill_end,
            replaying,
            spill: state.through > crate::state::cold::DENSE,
            progress: pos,
            req,
            state,
            images: vec![],
            pos,
            marks,
            dedup: 0,
            restore: pos > 0,
            prompt_space: PromptSpace::default(),
            reply: Default::default(),
            masks: vec![],
            awaiting: 0,
            forced: vec![],
            grammar: vec![],
            lookup: Lookup::default(),
            chances: None,
            drafted: 0,
            accepted: 0,
            cycles: 0,
            emitted: 0,
            finished: None,
            error: None,
            penalties,
            thinking,
        };
        if let Some(saved) = resume {
            lane.images = saved.images;
            lane.grammar = saved.grammar;
            lane.masks = saved.masks;
            lane.forced = saved.forced;
            lane.penalties = saved.penalties;
            lane.thinking = saved.thinking;
            lane.lookup = saved.lookup;
            lane.emitted = saved.emitted;
            lane.drafted = saved.drafted;
            lane.accepted = saved.accepted;
            lane.cycles = saved.cycles;
            lane.dedup = saved.dedup;
            lane.progress = saved.progress;
        }
        lane
    }

    pub fn suspend(mut self, leader: u64) -> (Request, State) {
        debug_assert!(self.ready());
        self.state.retire();
        self.req.blocked_by = Some(leader);
        self.req.waiter = None;
        self.req.resume = Some(Box::new(Continuation {
            images: self.images,
            grammar: self.grammar,
            masks: self.masks,
            forced: self.forced,
            penalties: self.penalties,
            thinking: self.thinking,
            lookup: self.lookup,
            emitted: self.emitted,
            drafted: self.drafted,
            accepted: self.accepted,
            cycles: self.cycles,
            dedup: self.dedup,
            progress: self.progress,
        }));
        (self.req, self.state)
    }

    pub fn growth(&self, rows: usize) -> usize {
        use crate::state::{ALIGN, PAGE};
        let g = self.state.geom;
        let pages = (self.pos + rows)
            .div_ceil(PAGE)
            .saturating_sub(self.state.pages.len());
        pages * (g.base_bytes().next_multiple_of(ALIGN) + g.window.next_multiple_of(ALIGN))
    }

    pub fn checkpoint_bytes(&self) -> usize {
        let g = self.state.geom;
        g.cell + g.draft_window + (32 << 10) + if g.compact { g.cached() } else { 0 }
    }

    pub fn prompt_rows(&mut self, rows: usize, free: usize) -> usize {
        if self.state.geom.sliding > 0 {
            // The live window has moved. Re-evaluate against the pages
            // left after expiry rather than a previous window's peak.
            self.prompt_space.reclaiming = false;
        }
        self.prompt_space.rows(
            self.pos..self.pos + rows,
            &self.marks,
            self.growth(rows),
            self.checkpoint_bytes(),
            free,
        )
    }
    pub fn boundary(&self) -> usize {
        self.marks.front().copied().unwrap_or(self.prefill_end)
    }

    pub fn job(&self) -> &Job {
        &self.req.job
    }
    pub fn remaining(&self) -> usize {
        self.req.input + self.job().max_tokens as usize - self.pos
    }
    pub fn decoding(&self) -> bool {
        self.pos >= self.prefill_end
    }
    pub fn ready(&self) -> bool {
        self.awaiting == 0
            && self.finished.is_none()
            && self.error.is_none()
            && self.req.cancelled.is_none()
    }
    pub fn rotary(&self) -> usize {
        crate::vision::position(self.state.geom.model.family, &self.job().images, self.pos)[0]
            as usize
    }
    pub fn history(&self) -> &[u32] {
        &self.job().prompt[..self.pos]
    }
    pub fn anchor(&self) -> u32 {
        self.job().prompt[self.pos]
    }
    pub fn policy(&self) -> Policy<'_> {
        let j = self.job();
        let mut policy = Policy {
            job: j,
            position: if self.decoding() {
                self.pos + 1
            } else {
                self.req.input
            },
            remaining: self.remaining(),
            penalties: self.penalties.as_deref(),
            masks: if !j.constrained || self.masks.is_empty() {
                None
            } else {
                let skip = if self.decoding() {
                    self.state.geom.model.vocab.div_ceil(32)
                } else {
                    0
                };
                Some(&self.masks[skip..])
            },
            strict: false,
            close: NONE,
            also_ends: NONE,
            cutoff: None,
            exclusion: None,
        };
        if let Some(t) = self.thinking {
            if t.open {
                policy.strict = j.strict_thinking;
                policy.cutoff = Some(Cutoff {
                    row: t.left,
                    end: &j.thinking_end[t.end..],
                    waits: j.constrained && t.end == 0,
                });
                if j.strict_thinking || !j.thinking_start.is_empty() {
                    policy.close = *j.thinking_end.last().unwrap();
                    policy.also_ends = j.also_ends;
                }
            } else {
                policy.close = *j.thinking_start.last().unwrap();
                if t.left == 0 {
                    let at = if j.thinking_header {
                        j.thinking_start.len() - 2
                    } else {
                        j.thinking_start.len() - 1
                    };
                    let after = if j.thinking_header {
                        &j.thinking_start[..at]
                    } else {
                        &[][..]
                    };
                    let mut read = 1;
                    for n in 1..=after.len() {
                        if j.prompt.ends_with(&after[..n]) {
                            read |= 1 << n;
                        }
                    }
                    policy.exclusion = Some((j.thinking_start[at], after, read));
                }
            }
        }
        policy
    }

    pub fn ask(&mut self, tokens: Vec<u32>, parents: Vec<u32>) -> Signal {
        self.awaiting = tokens.len() + 1;
        Signal {
            tokens,
            parents,
            ..self.req.signal(SignalKind::Mask)
        }
    }

    pub fn supply(&mut self, words: &[u32], forced: &[u32]) -> Result<()> {
        let s = self.state.geom.model;
        let stride = s.tokens().div_ceil(32);
        let width = s.vocab.div_ceil(32);
        ensure!(
            (1..=VERIFY + 1).contains(&self.awaiting) && words.len() == self.awaiting * stride,
            "incorrect mask shape"
        );
        ensure!(
            forced.len().is_multiple_of(2)
                && forced
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|p| (p[0] as usize) < self.awaiting && (p[1] as usize) < s.tokens()),
            "invalid forced tokens"
        );
        self.masks.clear();
        self.masks.resize(width * self.awaiting, 0);
        for (out, row) in self
            .masks
            .chunks_exact_mut(width)
            .zip(words.chunks_exact(stride))
        {
            out[..stride].copy_from_slice(row);
        }
        self.forced.clear();
        self.forced.extend_from_slice(forced);
        self.awaiting = 0;
        Ok(())
    }

    pub fn forced_close(&self) -> &[u32] {
        self.thinking
            .filter(|t| t.open && t.left == 0)
            .map_or(&[], |t| &self.job().thinking_end[t.end..])
    }

    pub fn select(&mut self, selected: &[u32], path: u32, signals: &mut Vec<Signal>) -> Result<()> {
        let shape = self.state.geom.model;
        let first = path == 0;
        ensure!(
            !selected.is_empty() && selected.iter().all(|&id| (id as usize) < shape.tokens()),
            "no finite admissible token"
        );
        let row = u32::BITS - path.leading_zeros();
        let next = *selected.last().unwrap();
        self.grammar.clear();
        self.grammar.extend(
            self.forced
                .as_chunks::<2>()
                .0
                .iter()
                .filter_map(|p| (p[0] == row).then_some(p[1])),
        );
        if self.grammar.first() == Some(&next) {
            self.grammar.remove(0);
        } else {
            self.grammar.clear();
        }
        self.masks.clear();
        self.forced.clear();
        let j = &mut self.req.job;
        for &id in selected {
            j.prompt.push(id);
            if let Some(p) = self.penalties.as_mut() {
                p[id as usize] += 1;
            }
            if let Some(t) = self.thinking.as_mut() {
                if !t.advance(j, id)? {
                    self.thinking = None;
                }
            }
        }
        if !first {
            self.pos += selected.len();
            self.state.advance(path);
        }
        let committed = self.pos - self.req.input;
        let limit = j.max_tokens as usize;
        let stop = committed < limit && shape.stops().contains(&next);
        let terminal = stop || committed + 1 >= limit;
        let end = if terminal {
            (committed + 1).min(limit)
        } else if first && !j.constrained {
            1
        } else {
            committed
        };
        if self.emitted < end {
            let tokens = j.prompt[self.req.input + self.emitted..self.req.input + end].to_vec();
            signals.push(Signal {
                tokens,
                ..self.req.signal(SignalKind::Tokens)
            });
            self.emitted = end;
        }
        if terminal {
            self.finished = Some(if stop { 0 } else { 1 });
        } else {
            self.lookup.append(&self.req.job.prompt);
        }
        Ok(())
    }

    pub fn done(&self, reason: u8) -> Signal {
        Signal {
            reason,
            count: self.emitted as u32,
            drafted: self.drafted,
            accepted: self.accepted,
            cycles: self.cycles,
            deduplicated: self.dedup as u32,
            ..self.req.signal(SignalKind::Done)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_cutoff_waits_only_for_the_first_admissible_token() {
        let job = Job {
            thinking_end: vec![10, 11],
            also_ends: 12,
            constrained: true,
            ..Job::default()
        };
        let mut t = Thinking::new(&job).unwrap();
        assert!(t.advance(&job, 9).unwrap());
        assert!(t.advance(&job, 10).unwrap());
        assert!(t.advance(&job, 9).is_err());
        assert!(!t.advance(&job, 11).unwrap());
        let job = Job {
            constrained: false,
            ..job
        };
        assert!(Thinking::new(&job).unwrap().advance(&job, 9).is_err());
    }

    #[test]
    fn reclaiming_a_large_entry_preserves_the_next_checkpoint_boundary() {
        let mut plan = PromptSpace::default();
        let marks = [288].into();
        assert_eq!(plan.rows(128..256, &marks, 40, 64, 30), 128);
        plan.checkpoint = true;
        assert_eq!(plan.rows(256..320, &marks, 20, 64, 240), 32);

        let mut fresh = PromptSpace {
            checkpoint: true,
            ..Default::default()
        };
        assert_eq!(fresh.rows(256..320, &marks, 20, 64, 240), 64);
        assert_eq!(fresh.rows(256..320, &marks, 20, 64, 72), 32);
    }
}
