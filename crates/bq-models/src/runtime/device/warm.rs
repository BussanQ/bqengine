//! Specialize the common prompt, cached suffix and verification pipelines
//! before the worker accepts a request. No provisional command is submitted.
mod cache;
use super::{Device, Target};
use crate::{
    ops::{Policy, Proposal},
    state::{Sequence, State, CHUNK, VERIFY},
    Job, Options,
};
use anyhow::Result;

impl Device {
    pub(in crate::runtime) fn prepare(&self, o: &Options, context: usize) -> Result<()> {
        let state = State::new(&self.gpu, self.geom, context)?;
        let job = Job {
            temperature: 0.8,
            top_p: 0.95,
            repetition: 1.,
            ..Job::default()
        };
        let w = &self.work;
        let policy = || Policy {
            job: &job,
            position: 0,
            remaining: VERIFY,
            penalties: None,
            masks: None,
            strict: false,
            close: u32::MAX,
            also_ends: u32::MAX,
            cutoff: None,
            exclusion: None,
        };
        let mut widths = vec![1, o.lanes.min(4) as usize];
        widths.dedup();
        for lanes in widths {
            let policies = (0..lanes).map(|_| policy()).collect::<Vec<_>>();
            let proposals = (0..lanes)
                .map(|_| Proposal {
                    anchor: 1,
                    history: &[3, 4],
                    depth: VERIFY - 1,
                    ..Default::default()
                })
                .collect::<Vec<_>>();
            let batch = |n: usize, pos: usize, decode: bool| {
                let seq = (0..lanes)
                    .map(|i| Sequence {
                        state: &state,
                        first: i * n,
                        rows: n,
                        pos,
                        rotary: pos,
                        capture: None,
                    })
                    .collect();
                self.storage.batch(seq, decode, n * lanes, n)
            };
            self.gpu.prepare(|p| {
                for n in [512, 32] {
                    let b = batch(n.min(CHUNK / lanes), 0, false);
                    if n == 32 {
                        self.draft.restore(p, w, &state, 480)?;
                    }
                    w.rope.prefill(p, &b, None)?;
                    self.forward(p, &b, None)?;
                    self.draft.prefill(p, w, &b)?;
                    w.project_head(p, &self.model.head, lanes, &w.head)?;
                    self.sampler.first(p, &self.storage, &w.logits, &policies)?;
                }
                let sizes = if o.verify_all {
                    &[8][..]
                } else {
                    &[2, 4, 8, 16]
                };
                for &n in sizes {
                    let b = batch(n, 512, true);
                    if n == 8 {
                        self.draft
                            .propose(p, w, &self.model.head, &b, &proposals, 0.)?;
                        self.draft
                            .ahead(p, w, &self.model.head, &b, &self.sampler)?;
                    }
                    w.rope.tree(p, &b)?;
                    self.forward(p, &b, None)?;
                    w.project_head(p, &self.model.head, b.n, &w.final_rows)?;
                    self.sampler
                        .verify(p, &self.storage, &w.logits, &b, &policies)?;
                    b.commit_kv(p)?;
                    match &self.target {
                        Target::Qwen(q) => q.commit(p, &b)?,
                        Target::Inkling(i) => i.commit(p, &b)?,
                        _ => {}
                    }
                    self.draft.commit(p, w, &b)?;
                    // Dummy destinations only specialize the fold pipelines.
                    let scratch = crate::state::Snapshot {
                        cell: state.next().clone(),
                        window: state.window.clone(),
                        pages: vec![],
                    };
                    self.fold(p, &crate::ops::Fold::new(&b, 0, 1, &scratch))?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }
}

use super::{Chunk, Step};
use crate::runtime::{
    budget::Budget,
    request::{Lane, Request},
};
use std::time::Instant;

type Point = (usize, usize, bool);

// Distinguish stalls from the cost of a kernel class. One slow first
// dispatch is expected. Two much slower repeats or a large drop in the
// price of a larger step warrant another measurement of the costly point.
const TIMING_TOLERANCE: f64 = 1.15;
fn unstable(samples: &[Vec<f64>]) -> Vec<usize> {
    samples
        .iter()
        .enumerate()
        .filter_map(|(i, times)| {
            let repeated_stall = times[1] > TIMING_TOLERANCE * times[0];
            let drop = samples
                .get(i + 1)
                .is_some_and(|next| times[1] > TIMING_TOLERANCE * next[1]);
            (repeated_stall || drop).then_some(i)
        })
        .collect()
}

/// Price the first and last rows within each group of kernels. On a
/// routed model the work grows with occupied routes within a group.
fn points(width: usize, routed: bool) -> Vec<Point> {
    let mut points = Vec::new();
    let narrow = width * 8;
    let last = (width * VERIFY).min(512);
    let mut first = 1;
    let mut ends = vec![
        2, 8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 192, 256, 384, 512, narrow,
    ];
    ends.sort_unstable();
    ends.dedup();
    for end in ends {
        let end = end.min(last);
        let start = first.max(width);
        first = end + 1;
        if end <= width {
            continue;
        }
        let cap = if end <= narrow { 8 } else { 16 };
        if routed && start < end {
            points.push((start, cap, false));
        }
        points.push((end, cap, routed && start < end));
        if end == narrow && width > 1 && end < last {
            points.push((end, 16, false));
        }
        if end == last {
            break;
        }
    }
    points
}

impl Device {
    fn replay(
        &mut self,
        budget: &Budget,
        width: usize,
        points: &[Point],
        start: usize,
    ) -> Result<Vec<f64>> {
        let limit = points.len() * VERIFY + 2;
        let mut times = vec![0.; points.len()];
        let mut jobs = Vec::with_capacity(width);
        let mut chunks = Vec::with_capacity(width);
        for i in 0..width {
            let mut state = State::new(&self.gpu, self.geom, limit)?;
            state.reserve(&self.gpu, 0, 1)?;
            let job = Job {
                id: i as u64 + 1,
                prompt: vec![i as u32],
                max_tokens: (limit - 1) as u32,
                top_p: 1.,
                repetition: 1.,
                ignore_eos: true,
                ..Job::default()
            };
            let req = Request::new(job, self.geom.model, limit)?;
            jobs.push(Lane::new(req, state, 0));
            chunks.push(Chunk {
                id: i,
                rows: 1,
                capture: None,
            });
        }
        self.prefill(&jobs, &chunks)?.finish()?;
        let mut signals = Vec::new();
        for (i, lane) in jobs.iter_mut().enumerate() {
            let mut anchor = i as u32;
            while self.geom.model.stops().contains(&anchor) {
                anchor += 1;
            }
            lane.pos = 1;
            lane.state.advance(0);
            lane.select(&[anchor], 0, &mut signals)?;
        }
        for k in 0..points.len() {
            let j = (k + start) % points.len();
            let (n, bound, _) = points[j];
            for l in &mut jobs {
                l.state.reserve(&self.gpu, l.pos, bound)?;
            }
            let since = Instant::now();
            let ids = (0..width).collect::<Vec<_>>();
            let chains = jobs.iter().map(|l| budget.chain(l)).collect();
            let mut step = Step {
                ids,
                chains,
                n,
                bound,
                floor: 0.,
                neural: true,
                ahead: true,
                since,
                encoded: None,
            };
            let command = match self.propose(&jobs, &mut step)? {
                super::Issued::Verify(command) => command,
                super::Issued::Draft(command) => {
                    command.finish()?;
                    self.verify(&jobs, &mut step)?
                }
            };
            command.finish()?;
            signals.clear();
            for (i, lane) in jobs.iter_mut().enumerate() {
                let (first, rows) = self.rows(i, &step)?;
                let kept = self.sampler.retained.get::<u32>(i) as usize;
                let path = self.storage.paths.get::<u32>(i);
                anyhow::ensure!(
                    (1..=rows).contains(&kept) && path.count_ones() as usize == kept,
                    "invalid retained path during calibration"
                );
                let mut tokens = [0u32; VERIFY];
                self.sampler
                    .selected
                    .at(first * 4)
                    .read(&mut tokens[..kept]);
                lane.select(&tokens[..kept], path, &mut signals)?;
            }
            times[j] = since.elapsed().as_secs_f64() * 1000.;
        }
        if let Some(a) = self.ahead.take() {
            a.ticket.finish()?;
        }

        Ok(times)
    }

    fn timings(
        &mut self,
        budget: &Budget,
        width: usize,
        points: &[Point],
    ) -> Result<(Vec<f64>, bool)> {
        // Rotate the first step so no shape always pays for the initial draft.
        let mut samples = vec![Vec::with_capacity(5); points.len()];
        for pass in 0..3 {
            let times = self.replay(budget, width, points, pass * points.len() / 3)?;
            for (sample, ms) in samples.iter_mut().zip(times) {
                sample.push(ms);
            }
        }
        for sample in &mut samples {
            sample.sort_by(f64::total_cmp);
        }
        let retry = unstable(&samples);
        if !retry.is_empty() {
            // The runway for a replay is bounded by the original shape
            // list. Only revisit the suspect measurements.
            let shapes: Vec<_> = retry.iter().map(|&i| points[i]).collect();
            for pass in 0..2 {
                let measured = self.replay(budget, width, &shapes, pass * shapes.len() / 2)?;
                for (&i, ms) in retry.iter().zip(measured) {
                    samples[i].push(ms);
                    samples[i].sort_by(f64::total_cmp);
                }
            }
        }
        // Use the median of three, or the second fastest of five on a
        // retry. A single unusually short step cannot set the price.
        let stable = unstable(&samples).is_empty();
        Ok((samples.into_iter().map(|s| s[1]).collect(), stable))
    }

    /// Time each endpoint on a private lane with real committed paths.
    /// A quick level check invalidates costs measured on a busier device.
    pub(in crate::runtime) fn calibrate(&mut self, budget: &mut Budget, o: &Options) -> Result<()> {
        let lanes = o.lanes as usize;
        let resident_ple = matches!(&self.target, Target::Qwen(q) if q.ple.resident);
        let cache = cache::Cache::new(&self.gpu, o, resident_ple);
        let mut recall = true;
        let mut width = 1;
        loop {
            let points = points(width, self.geom.model.experts != 0);
            let limit = points.len() * VERIFY + 2;
            let required = width
                * (self.geom.lane_bytes()
                    + (limit + VERIFY).div_ceil(crate::state::PAGE)
                        * (self.geom.base_bytes() + self.geom.window + (32 << 10))
                    + (128 << 10));
            if required
                > self
                    .gpu
                    .memory
                    .budget
                    .saturating_sub(self.gpu.memory.used.get())
            {
                break;
            }

            let prior = cache
                .as_ref()
                .filter(|_| recall)
                .and_then(|c| c.read(width, &points));
            if width == 1 || (width == lanes && prior.is_some()) {
                let mut level = self.replay(budget, width, &[*points.last().unwrap(); 3], 0)?;
                level.sort_by(f64::total_cmp);
                if prior
                    .as_ref()
                    .and_then(|v| v.last())
                    .is_some_and(|&saved| saved > TIMING_TOLERANCE * level[1])
                {
                    recall = false;
                }
            }
            let times = if let Some(times) = prior.filter(|_| recall) {
                times
            } else {
                let (times, stable) = self.timings(budget, width, &points)?;
                if let Some(cache) = cache.as_ref().filter(|_| stable) {
                    let _ = cache.save(width, &points, &times);
                }
                times
            };
            for ((n, cap, rising), ms) in points.into_iter().zip(times) {
                budget.costs.seed(width, n, cap, rising, ms);
            }
            if width == lanes {
                break;
            }
            width = if width < 8 {
                width + 1
            } else {
                (2 * width).min(lanes)
            };
        }
        if let Target::Qwen(q) = &mut self.target {
            q.ple.reset();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_stalled_points_without_discarding_a_normal_cold_start() {
        let mut times = [
            vec![30., 31., 180.],
            vec![49., 70., 72.],
            vec![110., 116., 119.],
            vec![88., 92., 93.],
        ];
        assert_eq!(unstable(&times), [1, 2]);
        times[1] = vec![49., 50., 51., 70., 72.];
        times[2] = vec![72., 73., 110., 116., 119.];
        assert!(unstable(&times).is_empty());
    }
}
