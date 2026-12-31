// SPDX-License-Identifier: Apache-2.0
// Scheduling policy adapted from Splash 1.9.3 engine/Scheduler.
//! CPU-only batch planning. The caller supplies only runnable lanes. A
//! suspended lane retains its position and can rejoin at any boundary.
use crate::state::{CHUNK, PAGE};
use std::time::{Duration, Instant};

const GAP: f64 = 500.;
const PROMOTE: Duration = Duration::from_secs(10);
const RETRY: Duration = Duration::from_millis(100);
const RESOURCE_LIMIT: Duration = Duration::from_secs(30);

#[derive(Default)]
pub(super) struct Wait {
    first: Option<Instant>,
    next: Option<Instant>,
}
impl Wait {
    pub fn refused(&mut self, now: Instant) {
        self.first.get_or_insert(now);
        self.next = Some(now + RETRY);
    }
    pub fn pending(&self) -> bool {
        self.first.is_some()
    }
    pub fn expired(&self, now: Instant) -> bool {
        self.first
            .is_some_and(|since| now.saturating_duration_since(since) >= RESOURCE_LIMIT)
    }
    pub fn ready(&self, now: Instant) -> bool {
        self.next.is_none_or(|next| now >= next)
    }
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

#[derive(Default)]
pub(super) struct Priority {
    pub tier: u8,
    behind: Duration,
}
impl Priority {
    pub fn new(tier: u8) -> Self {
        Self {
            tier,
            ..Self::default()
        }
    }
    pub fn account(&mut self, served: u8, elapsed: Duration) -> bool {
        if served >= self.tier {
            return false;
        }
        self.behind += elapsed;
        if self.behind < PROMOTE {
            return false;
        }
        self.behind = Duration::ZERO;
        self.tier -= 1;
        true
    }
}

// Accumulate small pauses. Sleeping after every short decode command
// repeatedly pays the latency of restarting an idle GPU.
#[derive(Default)]
pub(super) struct Throttle {
    debt: f64,
    until: Option<Instant>,
}
impl Throttle {
    pub fn charge(&mut self, now: Instant, elapsed: Duration, share: u32) {
        if share >= 100 {
            return;
        }
        self.debt += elapsed.as_secs_f64() * (100. / share as f64 - 1.);
        if self.debt >= 0.050 {
            self.flush(now);
        }
    }
    pub fn flush(&mut self, now: Instant) {
        if self.debt > 0. {
            self.until = Some(now + Duration::from_secs_f64(self.debt));
            self.debt = 0.;
        }
    }
    pub fn delay(&mut self, now: Instant) -> Option<f64> {
        let until = self.until?;
        if until > now {
            return Some((until - now).as_secs_f64() * 1000.);
        }
        self.until = None;
        self.debt = -(now - until).as_secs_f64().min(0.050);
        None
    }
}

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
    pub fn cycle_bound_ms(&self) -> f64 {
        if self.waiting_prompt {
            GAP
        } else {
            f64::INFINITY
        }
    }

    pub fn plan(&mut self, ready: impl Iterator<Item = Ready>, long_share: f64) -> Plan {
        let mut prompts = Vec::new();
        let mut decode = Vec::new();
        // A dispatch contains only the highest runnable tier. Promotion
        // is based on actual time served to a higher tier, never queue age.
        let mut tier = u8::MAX;
        for lane in ready {
            if lane.priority > tier {
                continue;
            }
            if lane.priority < tier {
                tier = lane.priority;
                prompts.clear();
                decode.clear();
            }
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
        // a fraction for long prompts at the same priority.
        if prompts.iter().map(|s| s.left).sum::<usize>() > limit {
            prompts.sort_by_key(|s| {
                (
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
    fn only_higher_priority_work_earns_one_command_after_ten_seconds() {
        let mut p = Priority::new(2);
        assert!(!p.account(2, Duration::from_secs(60)));
        assert!(!p.account(1, Duration::from_millis(9999)));
        assert!(p.account(0, Duration::from_millis(1)));
        assert_eq!(p.tier, 1);
        assert!(!p.account(1, Duration::from_secs(60)));
        assert!(p.account(0, Duration::from_secs(10)));
        assert_eq!(p.tier, 0);
        let mut scheduler = Scheduler::default();
        let lanes = [(1, 2, 0), (2, 0, 42), (3, 1, 10)].map(|(id, priority, left)| Ready {
            id,
            priority,
            left,
            waiting: Duration::from_secs(120),
        });
        assert!(
            matches!(scheduler.plan(lanes.into_iter(),0.35),Plan::Prompt(rows) if rows==[(2,42)])
        );
        let lanes = [(1, 1, 0), (2, 0, 0), (3, 0, 0)].map(|(id, priority, left)| Ready {
            id,
            priority,
            left,
            waiting: Duration::ZERO,
        });
        assert!(matches!(scheduler.plan(lanes.into_iter(),0.35),Plan::Decode(rows) if rows==[2,3]));
    }

    #[test]
    fn resource_wait_backs_off_and_clears_on_progress() {
        let now = Instant::now();
        let mut wait = Wait::default();
        assert!(wait.ready(now));
        wait.refused(now);
        assert!(!wait.ready(now + Duration::from_millis(99)));
        assert!(wait.ready(now + Duration::from_millis(100)));
        wait.refused(now + Duration::from_secs(29));
        assert!(!wait.expired(now + Duration::from_secs(29)));
        assert!(wait.expired(now + Duration::from_secs(30)));
        wait.clear();
        assert!(!wait.expired(now + Duration::from_secs(40)));
        assert!(wait.ready(now));
    }

    #[test]
    fn gpu_share_coalesces_short_commands() {
        let now = Instant::now();
        let mut throttle = Throttle::default();
        for _ in 0..4 {
            throttle.charge(now, Duration::from_millis(10), 50);
            assert_eq!(throttle.delay(now), None);
        }
        throttle.charge(now, Duration::from_millis(10), 50);
        assert_eq!(throttle.delay(now), Some(50.));
        assert_eq!(throttle.delay(now + Duration::from_millis(55)), None);
        throttle.charge(now, Duration::from_millis(50), 50);
        assert_eq!(throttle.delay(now), None);
        throttle.flush(now);
        assert_eq!(throttle.delay(now), Some(45.));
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
