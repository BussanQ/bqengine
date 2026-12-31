// SPDX-License-Identifier: Apache-2.0
// Scheduling policy adapted from Splash 1.9.3 engine/Scheduler.
//! CPU-only batch planning. The caller supplies only runnable lanes. A
//! suspended lane retains its position and can rejoin at any boundary.
use crate::state::{CHUNK, PAGE};
use std::time::Duration;

const GAP: f64 = 500.0;
#[derive(Clone, Copy)]
pub(super) struct Ready {
    pub id: usize,
    pub priority: u8,
    pub waiting: Duration,
    pub left: usize,
}
pub(super) enum Plan {
    Prompt(Vec<(usize, usize)>),
    Decode(Vec<usize>),
    Idle,
}

#[derive(Default)]
pub(super) struct Scheduler {
    // Debt is measured in time, not in kernel counts. A 2k-row prompt
    // and an eight-row tree can differ by two orders of magnitude.
    debt: f64,
    next_decode: bool,
    prompt_cost: f64,
    waiting_prompt: bool,
    waiting_decode: bool,
    rows: usize,
}

impl Scheduler {
    pub fn plan(&mut self, ready: impl Iterator<Item = Ready>, long_share: f64) -> Plan {
        let mut prompts = Vec::new();
        let mut decode = Vec::new();
        for lane in ready {
            if lane.left == 0 {
                decode.push(lane.id);
            } else {
                prompts.push(lane);
            }
        }
        self.waiting_prompt = !prompts.is_empty();
        self.waiting_decode = !decode.is_empty();
        if !self.waiting_decode || !self.waiting_prompt {
            self.debt = 0.;
        }
        self.rows = 0;
        if !decode.is_empty() && (prompts.is_empty() || self.next_decode || self.debt > 0.) {
            self.next_decode = false;
            return Plan::Decode(decode);
        }
        if prompts.is_empty() {
            return Plan::Idle;
        }
        let limit = if self.waiting_decode {
            let predicted = if self.prompt_cost > 0. {
                (GAP / self.prompt_cost) as usize
            } else {
                CHUNK / 8
            };
            (predicted / PAGE * PAGE).clamp(PAGE, CHUNK)
        } else {
            CHUNK
        };
        // Give short prompts a chance to finish in one command. Reserve
        // a fraction for long prompts, promoting lower priorities with age.
        if prompts.iter().map(|s| s.left).sum::<usize>() > limit {
            prompts.sort_by_key(|s| {
                (
                    s.priority.saturating_sub(s.waiting.as_secs().min(2) as u8),
                    s.left > limit,
                    s.left.min(limit),
                    std::cmp::Reverse(s.waiting),
                )
            });
        }
        let long = prompts.iter().filter(|s| s.left > limit).count();
        let mut reserve = if long != 0 && long != prompts.len() {
            ((limit as f64 * long_share).ceil() as usize)
                .next_multiple_of(PAGE)
                .min(limit.saturating_sub(PAGE))
        } else {
            0
        };
        let mut chunks = Vec::with_capacity(prompts.len());
        let mut left = limit;
        for (j, s) in prompts.iter().enumerate() {
            if left == 0 {
                break;
            }
            let share = if s.left > limit {
                let share = left / (prompts.len() - j);
                reserve = reserve.saturating_sub(share);
                share.max(PAGE)
            } else {
                (left.saturating_sub(reserve)).max(PAGE)
            }
            .min(left);
            let n = if s.left <= share {
                s.left
            } else if share >= PAGE {
                share / PAGE * PAGE
            } else {
                share
            };
            if n != 0 {
                chunks.push((s.id, n));
                left -= n;
            }
        }
        self.rows = limit - left;
        self.next_decode = true;
        Plan::Prompt(chunks)
    }

    pub fn completed(&mut self, elapsed: Duration, decode_share: f64) {
        let ms = elapsed.as_secs_f64() * 1000.;
        if self.rows != 0 {
            if self.rows >= 128 && ms > 0. {
                let rate = ms / self.rows as f64;
                self.prompt_cost = if self.prompt_cost == 0. {
                    rate
                } else {
                    0.75 * self.prompt_cost + 0.25 * rate
                };
            }
            if self.waiting_decode {
                self.debt = (self.debt + ms * decode_share).min(GAP);
            }
        } else if self.waiting_prompt {
            self.debt = (self.debt - ms).max(0.);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Default)]
    struct Queue {
        jobs: Vec<(usize, usize, usize, bool)>,
        schedule: Scheduler,
    }
    impl Queue {
        fn add(&mut self, id: usize, length: usize, processed: usize) {
            self.jobs.push((id, length, processed, false));
        }
        fn step(&mut self) -> Plan {
            let ready = self
                .jobs
                .iter()
                .filter(|j| !j.3)
                .map(|&(id, n, at, _)| Ready {
                    id,
                    left: n - at,
                    priority: 1,
                    waiting: Duration::ZERO,
                });
            let plan = self.schedule.plan(ready, 0.35);
            if let Plan::Prompt(chunks) = &plan {
                assert!(chunks.iter().map(|x| x.1).sum::<usize>() <= CHUNK);
                for &(id, n) in chunks {
                    let job = self.jobs.iter_mut().find(|j| j.0 == id).unwrap();
                    job.2 += n;
                    assert!(n > 0 && job.2 <= job.1);
                }
            }
            self.schedule.completed(Duration::from_millis(5), 0.5);
            plan
        }
    }
    #[test]
    fn mixed_arrivals_cancel_and_resume() {
        let mut q = Queue::default();
        q.add(1, 12000, 0);
        assert!(matches!(q.step(),Plan::Prompt(v) if v==[(1,2048)]));
        q.add(2, 128, 128);
        q.add(3, 64, 64);
        q.add(4, 256, 240);
        let mut batched = false;
        for _ in 0..20 {
            if let Plan::Decode(ids) = q.step() {
                batched |= ids.contains(&2) && ids.contains(&3);
            }
            if batched && q.jobs[3].2 == 256 && q.jobs[0].2 > 2048 {
                break;
            }
        }
        let pos = q.jobs[0].2;
        assert!(batched && q.jobs[3].2 == 256 && (2049..12000).contains(&pos));
        q.jobs.retain(|j| j.0 != 2);
        q.jobs[0].3 = true;
        assert!(matches!(q.step(),Plan::Decode(ids) if ids==[3,4]));
        assert_eq!(q.jobs[0].2, pos);
        q.jobs[0].3 = false;
        for _ in 0..40 {
            q.step();
            if q.jobs[0].2 == 12000 {
                break;
            }
        }
        assert_eq!(q.jobs[0].2, 12000);
        q.jobs.clear();
        assert!(matches!(q.step(), Plan::Idle));
    }
    #[test]
    fn prompt_does_not_starve_and_zero_share_alternates() {
        let mut scheduler = Scheduler::default();
        let lanes = [0, 64, 12000].map(|left| Ready {
            id: left,
            left,
            priority: 1,
            waiting: Duration::ZERO,
        });
        for _ in 0..3 {
            let Plan::Prompt(chunks) = scheduler.plan(lanes.into_iter(), 0.35) else {
                panic!()
            };
            assert_eq!(chunks[0], (64, 64));
            assert!(chunks[1].1 >= PAGE);
            scheduler.completed(Duration::from_millis(200), 0.);
            assert!(matches!(
                scheduler.plan(lanes.into_iter(), 0.35),
                Plan::Decode(_)
            ));
            scheduler.completed(Duration::from_millis(10), 0.);
        }
    }
}
