//! Admission, flow control and cancellation on a single model owner thread.
//! GPU commands use the graph's continuous batching and priority scheduler.
//! Neither consumer backpressure nor a synchronous status reader holds that thread.
use anyhow::{anyhow, bail, ensure, Context, Result};
use bq_core::{Event, Status};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc, Mutex,
    },
    thread::{self, JoinHandle, Thread},
    time::{Duration, Instant},
};
use tokio::sync::mpsc as events;

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub pending: usize,
    pub stream_events: usize,
    /// Includes queued and running input buffers, separate from Metal's budget.
    pub input_bytes: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            pending: 64,
            stream_events: 512,
            input_bytes: 512 << 20,
        }
    }
}

impl Limits {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=65536).contains(&self.pending)
                && (2..=1_000_000).contains(&self.stream_events)
                && self.input_bytes > 0,
            "invalid queue limits"
        );
        Ok(())
    }
}

pub struct Submission<J> {
    pub id: u64,
    pub job: J,
    pub since: Instant,
    pub deadline: Option<Instant>,
}
pub type Update = (u64, Result<Event>);

/// An implementation may borrow non-Send state created inside the worker.
/// A tick must return quickly after encoding a command. Wake the worker on
/// completion. The delay is a fallback timer for deadlines and idle maintenance.
pub trait Backend<J> {
    fn submit(&mut self, job: Submission<J>) -> Result<()>;
    fn cancel(&mut self, id: u64) -> Result<()>;
    fn tick(&mut self, out: &mut Vec<Update>) -> Result<Duration>;
    fn status(&mut self) -> Result<Status>;
    fn clear(&mut self) -> Result<()>;
    fn shutdown(&mut self) -> Result<()>;
}

#[derive(Clone)]
pub struct Cancellation {
    cancelled: Arc<AtomicBool>,
    worker: Thread,
}
impl Cancellation {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.worker.unpark();
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

pub struct Stream {
    id: u64,
    cancel: Cancellation,
    rx: events::Receiver<Event>,
    error: Arc<Mutex<Option<String>>>,
    done: bool,
}
impl Stream {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn cancellation(&self) -> Cancellation {
        self.cancel.clone()
    }
    pub fn cancel(&self) {
        self.cancel.cancel()
    }
    fn received(&mut self, event: Option<Event>) -> Option<Result<Event>> {
        if let Some(event) = event {
            self.done = matches!(event, Event::Done { .. });
            return Some(Ok(event));
        }
        self.done = true;
        let error = self
            .error
            .lock()
            .unwrap()
            .take()
            .unwrap_or_else(|| "engine closed before completing the request".into());
        Some(Err(anyhow!(error)))
    }
    pub async fn recv(&mut self) -> Option<Result<Event>> {
        if self.done {
            return None;
        }
        let e = self.rx.recv().await;
        self.received(e)
    }
    /// For synchronous hosts. Use recv() within an async runtime.
    pub fn blocking_recv(&mut self) -> Option<Result<Event>> {
        if self.done {
            return None;
        }
        let e = self.rx.blocking_recv();
        self.received(e)
    }
}
impl Iterator for Stream {
    type Item = Result<Event>;
    fn next(&mut self) -> Option<Self::Item> {
        self.blocking_recv()
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        if !self.done {
            self.cancel();
        }
    }
}

#[derive(Default)]
struct Usage {
    count: usize,
    bytes: usize,
}

struct Permit {
    usage: Arc<Mutex<Usage>>,
    bytes: usize,
}
impl Drop for Permit {
    fn drop(&mut self) {
        let mut used = self.usage.lock().unwrap();
        used.count -= 1;
        used.bytes -= self.bytes;
    }
}

struct Delivery {
    tx: events::Sender<Event>,
    cancel: Cancellation,
    error: Arc<Mutex<Option<String>>>,
    _permit: Permit,
    cancellation_sent: bool,
    discard: bool,
    deadline: Option<Instant>,
}
impl Delivery {
    fn fail(&self, message: impl Into<String>) {
        *self.error.lock().unwrap() = Some(message.into());
    }
}
enum Control<J> {
    Submit(Submission<J>, Delivery),
    Status(mpsc::Sender<Result<Status>>),
    Clear(mpsc::Sender<Result<()>>),
}

struct Inner<J> {
    limits: Limits,
    usage: Arc<Mutex<Usage>>,
    closed: Arc<AtomicBool>,
    next: AtomicU64,
    tx: mpsc::SyncSender<Control<J>>,
    worker: Thread,
    join: Mutex<Option<JoinHandle<Result<()>>>>,
}
impl<J> Inner<J> {
    fn stop(&self) -> Result<()> {
        self.closed.store(true, Ordering::Release);
        self.worker.unpark();
        let mut lock = self.join.lock().unwrap();
        if let Some(handle) = lock.take() {
            handle
                .join()
                .map_err(|_| anyhow!("model worker panicked"))??;
        }
        Ok(())
    }
    fn send(&self, c: Control<J>) -> Result<()> {
        ensure!(!self.closed.load(Ordering::Acquire), "engine is shut down");
        self.tx.try_send(c).map_err(|e| match e {
            mpsc::TrySendError::Disconnected(_) => anyhow!("model worker stopped"),
            mpsc::TrySendError::Full(_) => anyhow!("engine control queue full"),
        })?;
        self.worker.unpark();
        Ok(())
    }
}
impl<J> Drop for Inner<J> {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

pub struct Scheduler<J>(Arc<Inner<J>>);
impl<J> Clone for Scheduler<J> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

/// New jobs and control commands are bounded. A stalled receiver is cancelled
/// independently once its output buffer fills, with the failure after queued IDs.
impl<J: Send + 'static> Scheduler<J> {
    pub fn start<M: Send + 'static>(
        limits: Limits,
        start: impl FnOnce(Worker<J, M>) -> Result<()> + Send + 'static,
    ) -> Result<(Self, M)> {
        limits.validate()?;
        let (tx, rx) = mpsc::sync_channel(limits.pending + 8);
        let (ready, opened) = mpsc::sync_channel(1);
        let closed = Arc::new(AtomicBool::new(false));
        let usage = Arc::new(Mutex::new(Usage::default()));
        let worker = Worker {
            closed: closed.clone(),
            rx,
            ready: Some(ready),
            usage: usage.clone(),
        };
        let join = thread::Builder::new()
            .name("bq-model".to_string())
            .stack_size(16 << 20)
            .spawn(move || start(worker))?;
        let meta = match opened.recv() {
            Ok(meta) => meta,
            Err(_) => {
                join.join()
                    .map_err(|_| anyhow!("model worker panicked on startup"))??;
                bail!("model worker did not start");
            }
        };
        Ok((
            Self(Arc::new(Inner {
                limits,
                usage,
                closed,
                next: AtomicU64::new(1),
                tx,
                worker: join.thread().clone(),
                join: Mutex::new(Some(join)),
            })),
            meta,
        ))
    }

    pub fn submit(
        &self,
        job: J,
        since: Instant,
        timeout: Option<Duration>,
        bytes: usize,
    ) -> Result<Stream> {
        self.submit_with(since, timeout, bytes, || Ok((job, bytes)))
    }

    /// Reserve queue space before expensive template, grammar or media work.
    /// Preparation runs on the producer thread. A failed preparation, timeout
    /// or failed handoff releases both the slot and its memory reservation.
    pub fn submit_with(
        &self,
        since: Instant,
        timeout: Option<Duration>,
        bytes: usize,
        prepare: impl FnOnce() -> Result<(J, usize)>,
    ) -> Result<Stream> {
        ensure!(
            !self.0.closed.load(Ordering::Acquire),
            "engine is shut down"
        );
        let deadline = timeout
            .map(|d| since.checked_add(d).context("deadline overflow"))
            .transpose()?;
        ensure!(
            deadline.is_none_or(|end| end > Instant::now()),
            "request deadline exceeded"
        );
        let mut permit = {
            let mut u = self.0.usage.lock().unwrap();
            ensure!(u.count < self.0.limits.pending, "request queue full");
            ensure!(
                bytes <= self.0.limits.input_bytes - u.bytes,
                "input memory budget exhausted"
            );
            u.bytes += bytes;
            u.count += 1;
            Permit {
                usage: self.0.usage.clone(),
                bytes,
            }
        };
        let (job, actual) = prepare()?;
        ensure!(
            deadline.is_none_or(|d| d > Instant::now()),
            "request deadline exceeded during preparation"
        );
        if actual != permit.bytes {
            let mut u = permit.usage.lock().unwrap();
            let other = u.bytes - permit.bytes;
            ensure!(
                actual <= self.0.limits.input_bytes - other,
                "prepared input exceeds memory budget"
            );
            u.bytes = other + actual;
            permit.bytes = actual;
        }
        let id = self
            .0
            .next
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| anyhow!("request id space exhausted"))?;
        let cancel = Cancellation {
            cancelled: Arc::new(AtomicBool::new(false)),
            worker: self.0.worker.clone(),
        };
        let (tx, rx) = events::channel(self.0.limits.stream_events);
        let error = Arc::new(Mutex::new(None));
        self.0.send(Control::Submit(
            Submission {
                id,
                job,
                since,
                deadline,
            },
            Delivery {
                tx,
                cancel: cancel.clone(),
                error: error.clone(),
                _permit: permit,
                cancellation_sent: false,
                discard: false,
                deadline,
            },
        ))?;
        Ok(Stream {
            id,
            cancel,
            rx,
            error,
            done: false,
        })
    }

    pub fn status(&self) -> Result<Status> {
        if self.0.closed.load(Ordering::Acquire) {
            return Ok(Status {
                closed: true,
                ..Default::default()
            });
        }
        let (tx, rx) = mpsc::channel();
        self.0.send(Control::Status(tx))?;
        rx.recv().context("model worker stopped")?
    }

    pub fn clear_cache(&self) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.0.send(Control::Clear(tx))?;
        rx.recv().context("model worker stopped")?
    }
    pub fn shutdown(&self) -> Result<()> {
        self.0.stop()
    }
}

pub struct Worker<J, M> {
    closed: Arc<AtomicBool>,
    rx: mpsc::Receiver<Control<J>>,
    ready: Option<mpsc::SyncSender<M>>,
    usage: Arc<Mutex<Usage>>,
}

impl<J, M> Worker<J, M> {
    pub fn run(mut self, mut backend: impl Backend<J>, meta: M) -> Result<()> {
        self.ready
            .take()
            .unwrap()
            .send(meta)
            .map_err(|_| anyhow!("caller left during model load"))?;
        let mut live = HashMap::new();
        let result = self.pump(&mut backend, &mut live);
        self.closed.store(true, Ordering::Release);
        if let Err(e) = &result {
            for d in live.values() {
                d.fail(format!("model worker failed: {e:#}"));
            }
            // A failed graph may have an outstanding command. Its destructor
            // synchronizes before freeing buffers. Never issue another tick.
            return result;
        }
        backend.shutdown()
    }

    fn pump(
        &mut self,
        backend: &mut impl Backend<J>,
        live: &mut HashMap<u64, Delivery>,
    ) -> Result<()> {
        let mut updates = Vec::new();
        loop {
            // Limit a burst of producers so the ready decode lanes always get
            // a tick. The graph interleaves prefill chunks and decode batches.
            let mut full = true;
            for _ in 0..16 {
                let Ok(cmd) = self.rx.try_recv() else {
                    full = false;
                    break;
                };
                match cmd {
                    Control::Submit(job, delivery) => {
                        if self.closed.load(Ordering::Acquire) {
                            delivery.fail("engine is shut down");
                            continue;
                        }
                        if delivery.tx.is_closed() {
                            continue;
                        }
                        if job.deadline.is_some_and(|end| end <= Instant::now()) {
                            delivery.fail("request deadline exceeded");
                            continue;
                        }
                        let id = job.id;
                        match backend.submit(job) {
                            Ok(()) => {
                                live.insert(id, delivery);
                            }
                            Err(e) => delivery.fail(format!("{e:#}")),
                        }
                    }
                    Control::Status(reply) => {
                        let _ = reply.send(backend.status().map(|mut status| {
                            status.queued = self
                                .usage
                                .lock()
                                .unwrap()
                                .count
                                .saturating_sub(status.active);
                            status
                        }));
                    }
                    Control::Clear(reply) => {
                        let _ = reply.send(
                            if live.is_empty() && self.usage.lock().unwrap().count == 0 {
                                backend.clear()
                            } else {
                                Err(anyhow!("cannot clear an active cache"))
                            },
                        );
                    }
                }
            }
            let closing = self.closed.load(Ordering::Acquire);
            let now = Instant::now();
            for (&id, d) in live.iter_mut() {
                if !d.cancellation_sent
                    && (closing
                        || d.tx.is_closed()
                        || d.cancel.is_cancelled()
                        || d.deadline.is_some_and(|t| t <= now))
                {
                    backend.cancel(id)?;
                    d.cancellation_sent = true;
                }
            }
            if closing && live.is_empty() {
                return Ok(());
            }
            let mut delay = backend.tick(&mut updates)?.min(Duration::from_millis(500));
            for (id, result) in updates.drain(..) {
                let Some(d) = live.get_mut(&id) else {
                    continue;
                };
                if d.discard {
                    if matches!(result, Ok(Event::Done { .. }) | Err(_)) {
                        live.remove(&id);
                    }
                    continue;
                }
                match result {
                    Ok(event) => {
                        let done = matches!(event, Event::Done { .. });
                        match d.tx.try_send(event) {
                            Ok(()) if !done => continue,
                            Ok(()) => {}
                            Err(e) => {
                                if let events::error::TrySendError::Full(_) = e {
                                    d.fail("consumer fell behind; request cancelled");
                                }
                                if !done {
                                    if !d.cancellation_sent {
                                        backend.cancel(id)?;
                                    }
                                    d.cancellation_sent = true;
                                    d.discard = true;
                                    // Admission remains charged until the backend retires the lane.
                                    delay = Duration::ZERO;
                                    continue;
                                }
                            }
                        }
                    }
                    Err(e) => d.fail(format!("{e:#}")),
                }
                live.remove(&id);
            }
            if full || delay.is_zero() || (closing && live.is_empty()) {
                continue;
            }
            for d in live.values() {
                if let Some(end) = d.deadline.filter(|_| !d.cancellation_sent) {
                    delay = delay.min(end.saturating_duration_since(Instant::now()));
                }
            }
            thread::park_timeout(delay);
        }
    }
}

#[cfg(test)]
mod tests;
