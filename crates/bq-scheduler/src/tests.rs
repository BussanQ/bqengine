use super::*;
use bq_core::{FinishReason, Metrics, Usage};

#[derive(Default)]
struct Fake {
    counts: HashMap<u64, u32>,
    started: Vec<u64>,
    cancel: Vec<u64>,
}
fn done(reason: FinishReason) -> Event {
    Event::Done {
        reason,
        usage: Usage::default(),
        metrics: Metrics::default(),
        stop_sequence: None,
    }
}
impl Backend<u32> for Fake {
    fn submit(&mut self, j: Submission<u32>) -> Result<()> {
        ensure!(j.job > 0, "empty synthetic request");
        self.started.push(j.id);
        self.counts.insert(j.id, j.job);
        Ok(())
    }
    fn cancel(&mut self, id: u64) -> Result<()> {
        self.cancel.push(id);
        Ok(())
    }
    fn status(&mut self) -> Result<Status> {
        Ok(Status {
            active: self.counts.len(),
            ..Default::default()
        })
    }
    fn clear(&mut self) -> Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> Result<()> {
        ensure!(self.counts.is_empty(), "unreleased requests");
        Ok(())
    }
    fn tick(&mut self, out: &mut Vec<Update>) -> Result<Duration> {
        for id in self.started.drain(..) {
            out.push((
                id,
                Ok(Event::Start {
                    id,
                    input_tokens: 1,
                }),
            ));
        }
        for id in self.cancel.drain(..) {
            self.counts.remove(&id);
            out.push((id, Ok(done(FinishReason::Cancelled))));
        }
        self.counts.retain(|&id, n| {
            if *n == u32::MAX {
                return true;
            }
            *n -= 1;
            out.push((
                id,
                Ok(Event::Delta {
                    ids: vec![*n],
                    text: "x".into(),
                    reasoning: String::new(),
                }),
            ));
            if *n == 0 {
                out.push((id, Ok(done(FinishReason::Stop))));
                false
            } else {
                true
            }
        });
        Ok(if self.counts.values().all(|&v| v == u32::MAX) {
            Duration::from_secs(1)
        } else {
            Duration::ZERO
        })
    }
}
fn open(limit: Limits) -> Scheduler<u32> {
    Scheduler::start(limit, |w| w.run(Fake::default(), ()))
        .unwrap()
        .0
}
#[test]
fn cancel_and_release_while_another_stream_finishes() {
    let scheduler = open(Limits {
        pending: 2,
        input_bytes: 12,
        ..Default::default()
    });
    let mut a = scheduler
        .submit(u32::MAX, Instant::now(), None, 10)
        .unwrap();
    assert!(matches!(a.next().unwrap().unwrap(), Event::Start { .. }));
    assert!(scheduler.submit(2, Instant::now(), None, 4).is_err());
    assert!(scheduler.clear_cache().is_err());
    let b = scheduler.submit(1, Instant::now(), None, 2).unwrap();
    assert!(matches!(
        b.last().unwrap().unwrap(),
        Event::Done {
            reason: FinishReason::Stop,
            ..
        }
    ));
    a.cancellation().cancel();
    assert!(matches!(
        a.next().unwrap().unwrap(),
        Event::Done {
            reason: FinishReason::Cancelled,
            ..
        }
    ));
    assert!(a.next().is_none());
    assert_eq!(scheduler.status().unwrap().active, 0);
    scheduler.clear_cache().unwrap();
    scheduler.shutdown().unwrap();
    assert!(scheduler.status().unwrap().closed);
    assert!(scheduler.submit(1, Instant::now(), None, 1).is_err());
}
#[test]
fn backpressure_is_local_and_queue_survives_rejection() {
    let scheduler = open(Limits {
        stream_events: 3,
        ..Default::default()
    });
    let slow = scheduler.submit(24, Instant::now(), None, 1).unwrap();
    let bad = scheduler.submit(0, Instant::now(), None, 1).unwrap();
    assert!(bad.last().unwrap().is_err());
    let b = scheduler.submit(1, Instant::now(), None, 1).unwrap();
    assert!(b.last().unwrap().is_ok());
    assert!(slow
        .last()
        .unwrap()
        .unwrap_err()
        .to_string()
        .contains("fell behind"));
    scheduler.shutdown().unwrap();
}
#[test]
fn async_receiver_drop_and_shutdown() {
    let s = open(Limits::default());
    let mut a = s.submit(u32::MAX, Instant::now(), None, 1).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    rt.block_on(async {
        assert!(a.recv().await.unwrap().is_ok());
    });
    drop(a);
    let mut b = s
        .submit(u32::MAX, Instant::now(), Some(Duration::from_millis(25)), 1)
        .unwrap();
    assert!(matches!(b.next().unwrap().unwrap(), Event::Start { .. }));
    assert!(matches!(
        b.next().unwrap().unwrap(),
        Event::Done {
            reason: FinishReason::Cancelled,
            ..
        }
    ));
    assert_eq!(s.status().unwrap().active, 0);
    s.shutdown().unwrap();
}
#[test]
fn startup_failure_keeps_diagnostic() {
    let result =
        Scheduler::<u32>::start(Limits::default(), |_: Worker<u32, ()>| bail!("bad fixture"));
    assert!(result.err().unwrap().to_string().contains("bad fixture"));
}

#[test]
fn admission_precedes_expensive_preparation_and_refunds_failures() {
    let s = open(Limits {
        pending: 1,
        input_bytes: 32,
        ..Default::default()
    });
    assert!(s
        .submit_with(Instant::now(), None, 33, || panic!("over budget"))
        .is_err());
    assert!(s
        .submit_with(Instant::now(), None, 1, || Ok((5, 33)))
        .is_err());
    assert!(s
        .submit_with(Instant::now(), None, 10, || bail!("decode failed"))
        .is_err());
    let stream = s
        .submit_with(Instant::now(), None, 32, || {
            assert!(s
                .submit_with(Instant::now(), None, 1, || panic!("queue full"))
                .is_err());
            assert!(s.clear_cache().is_err());
            Ok((1, 8))
        })
        .unwrap();
    assert!(stream.last().unwrap().is_ok());
    s.shutdown().unwrap();
}
