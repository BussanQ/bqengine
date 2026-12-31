//! The model worker admits jobs, packs batches and publishes only completed
//! GPU work. The first field of Core is dropped before any of its buffers.
mod budget;
mod cache;
mod capacity;
mod device;
mod disk;
mod lookup;
mod reply;
mod request;
mod scheduler;
use scheduler::{Plan, Ready, Scheduler};

use self::{
    budget::Budget,
    cache::Cache,
    device::{Chunk, Device, Issued, Step},
    request::{Lane, Request},
};
use crate::{
    abi::SplashTreeRow,
    descriptor::Descriptor,
    gpu::{Gpu, Pressure, Ticket},
    state::{State, MAX_LANES, PAGE},
    Counters, Job, Options, Signal, SignalKind,
};
use anyhow::{ensure, Context, Result};
use std::{
    collections::VecDeque,
    path::Path,
    rc::Rc,
    time::{Duration, Instant},
};

pub struct Runtime(Option<Box<Core>>);

enum Command {
    Prompt(Ticket, Vec<Chunk>),
    Draft(Ticket, Step),
    Wait(Step),
    Verify(Ticket, Step),
}
struct Core {
    command: Option<Command>,
    device: Option<Device>,
    gpu: Rc<Gpu>,
    descriptor: Descriptor,
    has_vision: bool,
    load_peak: usize,
    capacity: usize,
    room: capacity::Room,
    control: Instant,
    pending: VecDeque<Request>,
    active: Vec<Lane>,
    spare: Vec<State>,
    events: Vec<Signal>,
    counters: Counters,
    cache: Cache,
    budget: Budget,
    spill: bool,
    options: Options,
    last_idle: Instant,
    next_gpu: Instant,
    last_launch: Instant,
    scheduler: Scheduler,
}

pub fn open(options: &Options) -> Result<Runtime> {
    let mut resolved = options.clone();
    resolved.disk = disk::quota(options);
    ensure!(
        !options.spill || resolved.disk > 0,
        "no SSD space for forced KV spill"
    );
    let options = &resolved;
    ensure!(
        (1..=MAX_LANES as u32).contains(&options.lanes)
            && options.activations <= 3
            && options.decode_share.is_finite()
            && options.decode_share >= 0.
            && options.long_share > 0.
            && options.long_share <= 1.
            && (1..=100).contains(&options.gpu_share),
        "invalid runtime options"
    );
    let d = Descriptor::load(
        Path::new(&options.root),
        &options.loop_adapter,
        options.context,
    )?;
    let mut device = Device::new(options, &d, None)?;
    let gpu = device.gpu.clone();
    let limit = gpu.limit;
    let g = device.geom;
    let budget = gpu.memory.budget;
    let available = budget.saturating_sub(gpu.memory.used.get());
    let lanes = options.lanes as usize;
    let sizes = capacity::Footprint::new(g, false);
    let overhead = lanes * sizes.fixed(g, d.shape.maximum as usize);
    let capacity = available.saturating_sub(overhead);
    let pages = sizes.resident_pages(capacity);
    let wanted = if options.context == 0 {
        d.shape.native
    } else {
        options.context
    } as usize;
    let ask_spill = options.disk > 0 && g.model.hyper() && (options.spill || wanted > pages * PAGE);
    let spill_pages = if ask_spill {
        device.configure_pager(options, capacity, wanted.div_ceil(PAGE), pages)?
    } else {
        0
    };
    let spill = spill_pages > 0 && (options.spill || spill_pages > pages);
    let pages = if spill { spill_pages } else { pages };
    let context = if options.context == 0 {
        (pages * PAGE).min(d.shape.native as usize) as u32
    } else {
        options.context
    };
    ensure!(context>0 && context as usize<=pages*PAGE,
        "model, lanes and requested context exceed the Metal memory budget ({budget} bytes, {} tokens available)",pages*PAGE);
    device.prepare(options, context as usize)?;
    let counters = Counters {
        lanes: options.lanes,
        context,
        budget: limit as u64,
        disk_limit: options.disk,
        ..Default::default()
    };
    let has_vision = device.vision.is_some();
    let load_peak = gpu.memory.peak.get();
    let mut policy = Budget::default();
    policy.auto = !options.verify_all;
    policy.streaming = device.experts.is_some();
    policy.stream_limit = (lanes + 8).next_multiple_of(32);
    if policy.auto && device.experts.is_none() {
        device.calibrate(&mut policy, options)?;
    }
    let now = Instant::now();
    let room = capacity::Room {
        memory: budget.saturating_sub(gpu.memory.used.get() + overhead),
        disk: options.disk,
    };
    let core = Core {
        room,
        spill,
        command: None,
        device: Some(device),
        gpu,
        descriptor: d,
        has_vision,
        load_peak,
        capacity,
        control: now,
        pending: VecDeque::new(),
        active: vec![],
        spare: vec![],
        events: vec![],
        counters,
        cache: Cache::new(disk::Disk::open(options, g)?),
        budget: policy,
        options: options.clone(),
        last_idle: now,
        next_gpu: now,
        last_launch: now,
        scheduler: Scheduler::default(),
    };
    Ok(Runtime(Some(Box::new(core))))
}

impl Runtime {
    fn core(&mut self) -> Result<&mut Core> {
        self.0.as_deref_mut().context("runtime closed")
    }
    pub fn submit(&mut self, job: Job) -> Result<()> {
        let c = self.core()?;
        ensure!(
            !c.pending.iter().any(|r| r.job.id == job.id)
                && !c.active.iter().any(|l| l.job().id == job.id),
            "duplicate request id"
        );
        crate::vision::validate(&job, c.descriptor.shape, &c.options, c.has_vision)?;
        let req = Request::new(job, c.descriptor.shape, c.counters.context as usize)?;
        let place = c
            .pending
            .partition_point(|r| r.job.priority <= req.job.priority);
        c.pending.insert(place, req);
        c.counters.submitted += 1;
        Ok(())
    }

    pub fn tick(&mut self) -> Result<f64> {
        let c = self.core()?;
        let delay = c.tick()?;
        Ok(if c.cache.pump(false)? {
            delay
        } else {
            delay.min(2.)
        })
    }
    pub fn drain(&mut self) -> Result<Vec<Signal>> {
        Ok(std::mem::take(&mut self.core()?.events))
    }
    pub fn cancel(&mut self, id: u64, stop: bool) -> Result<()> {
        let c = self.core()?;
        let reason = if stop { 0 } else { 2 };
        if let Some(req) = c.pending.iter_mut().find(|r| r.job.id == id) {
            req.cancelled = Some(reason);
        }
        if let Some(l) = c.active.iter_mut().find(|l| l.job().id == id) {
            l.req.cancelled = Some(reason);
            l.awaiting = 0;
        }
        Ok(())
    }
    pub fn supply(&mut self, id: u64, words: &[u32], forced: &[u32]) -> Result<()> {
        let lane = self
            .core()?
            .active
            .iter_mut()
            .find(|l| l.job().id == id)
            .context("unknown request")?;
        lane.supply(words, forced)
    }
    pub fn counters(&self) -> Result<Counters> {
        let c = self.0.as_ref().context("runtime closed")?;
        let mut out = c.counters.clone();
        out.active = c.active.len() as u32;
        out.memory = c.gpu.memory.used.get() as u64;
        out.peak = c.gpu.memory.peak.get() as u64;
        out.cache = c.cache.bytes() as u64;
        out.disk = c.cache.disk.as_ref().map_or(0, disk::Disk::bytes);
        out.pressure = c.gpu.pressure() != Pressure::Normal;
        if let Some(device) = &c.device {
            device.totals(&mut out);
        }
        Ok(out)
    }
    pub fn idle(&self) -> bool {
        self.0
            .as_ref()
            .is_none_or(|c| c.command.is_none() && c.pending.is_empty() && c.active.is_empty())
    }
    pub fn flush(&mut self) -> Result<bool> {
        self.core()?.cache.pump(false)
    }
    pub fn close(&mut self, purge: bool) -> Result<()> {
        if let Some(mut c) = self.0.take() {
            c.command.take();
            c.cache.pump(true)?;
            if let Some(d) = &mut c.cache.disk {
                if purge {
                    d.purge()?;
                }
                d.write_result()?;
            }
        }
        Ok(())
    }
}

impl Core {
    fn failed(&mut self, id: u64, message: String, timeout: bool) {
        self.events.push(Signal {
            id,
            kind: SignalKind::Error,
            message,
            ..Default::default()
        });
        if timeout {
            self.counters.timeouts += 1;
        } else {
            self.counters.failed += 1;
        }
    }
    fn finished(&mut self, done: Signal) {
        if done.reason == 2 {
            self.counters.cancelled += 1;
        } else {
            self.counters.completed += 1;
        }
        self.events.push(done);
    }
    fn reap(&mut self) {
        let mut i = 0;
        while i < self.active.len() {
            let lane = &self.active[i];
            let expired = lane.req.expired();
            let reason = lane.req.cancelled.or(lane.finished);
            if !expired && reason.is_none() && lane.error.is_none() {
                i += 1;
                continue;
            }
            let mut lane = self.active.remove(i);
            if expired {
                self.failed(lane.job().id, "request deadline exceeded".into(), true);
            } else if let Some(message) = lane.error.take() {
                self.failed(lane.job().id, message, false);
            } else {
                let reason = reason.unwrap();
                if reason != 2 {
                    if let Some((at, checkpoint)) = lane.reply.take() {
                        self.cache.publish(&lane.req, at, checkpoint);
                    }
                }
                self.finished(lane.done(reason));
            }
            lane.state.retire();
            self.spare.push(lane.state);
            self.last_idle = Instant::now();
        }
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].expired() {
                let req = self.pending.remove(i).unwrap();
                self.failed(req.job.id, "request deadline exceeded".into(), true);
            } else if let Some(reason) = self.pending[i].cancelled {
                let req = self.pending.remove(i).unwrap();
                self.finished(Signal {
                    reason,
                    ..req.signal(SignalKind::Done)
                });
            } else {
                i += 1;
            }
        }
    }

    /// Release graph weights and workspaces without dropping the queue,
    /// pipeline cache, sealed prefix marks or accumulated usage counters.
    fn release(&mut self) {
        self.spare.clear();
        if let Some(device) = self.device.take() {
            device.totals(&mut self.counters);
        }
    }

    fn resume(&mut self) -> Result<()> {
        if self.device.is_some() {
            return Ok(());
        }
        if !self.cache.reserve(&self.gpu, self.load_peak) {
            self.cache.pump(true)?;
        }
        let mut device = Device::new(&self.options, &self.descriptor, Some(self.gpu.clone()))?;
        if self.spill {
            let pages = (self.counters.context as usize).div_ceil(PAGE);
            ensure!(
                device.configure_pager(&self.options, self.capacity, pages, 0)? >= pages,
                "restoring sparse KV readers"
            );
        }
        self.device = Some(device);
        Ok(())
    }

    fn admit(&mut self) -> Result<()> {
        if !self.pending.is_empty() && self.device.is_none() {
            if let Err(e) = self.resume() {
                while let Some(req) = self.pending.pop_front() {
                    self.failed(req.job.id, format!("reloading model: {e:#}"), false);
                }
                return Ok(());
            }
        }
        if self.pending.is_empty() || self.active.len() >= self.options.lanes as usize {
            return Ok(());
        }
        if self.active.is_empty() {
            self.budget.begin_group();
        }
        let g = self.device.as_ref().unwrap().geom;
        let sizes = capacity::Footprint::new(g, self.spill);
        let need = |r: &Request, pos| sizes.admission(r.input, pos, r.job.max_tokens);
        let mut room = self.room;
        for l in &self.active {
            if !room.reserve(need(&l.req, l.pos)) {
                return Ok(());
            }
        }
        while self.active.len() < self.options.lanes as usize {
            let Some(at) = self
                .pending
                .iter_mut()
                .position(|r| !self.cache.defer(r, &mut self.active))
            else {
                break;
            };
            if !room.reserve(need(&self.pending[at], 0)) && !self.active.is_empty() {
                break;
            }
            let req = self.pending.remove(at).unwrap();
            let gpu = &self.gpu;
            let context = self.counters.context as usize;
            let reused = !self.spare.is_empty();
            let mut state = if let Some(state) = self.spare.pop() {
                state
            } else {
                if !self
                    .cache
                    .reserve(gpu, g.lane_bytes() + 3 * (context / PAGE + 1) * 8 + 65536)
                {
                    if self.active.is_empty() {
                        self.failed(
                            req.job.id,
                            "not enough memory for a state lane".into(),
                            false,
                        );
                        continue;
                    }
                    self.pending.insert(at, req);
                    break;
                }
                State::new(gpu, g, context)?
            };
            let (pos, disk) = self.cache.restore(gpu, &req, &mut state)?;
            if pos == 0 && reused {
                state.reset();
            }
            self.counters.disk_tokens += disk as u64;
            if pos > 0 {
                self.counters.hits += 1;
                self.counters.reused += pos as u64;
            }
            let mut lane = Lane::new(req, state, pos);
            if !lane.job().images.is_empty() {
                match self
                    .device
                    .as_ref()
                    .unwrap()
                    .vision
                    .as_ref()
                    .unwrap()
                    .encode(gpu, lane.job())
                {
                    Ok(embeddings) => lane.images = embeddings,
                    Err(e) => {
                        self.failed(lane.job().id, format!("{e:#}"), false);
                        continue;
                    }
                }
                lane.req.job.pixels = Vec::new();
            }
            self.events.push(Signal {
                count: pos as u32,
                disk: disk as u32,
                ..lane.req.signal(SignalKind::Start)
            });
            if lane.job().constrained {
                self.events.push(lane.ask(vec![], vec![]));
            }
            self.active.push(lane);
        }
        Ok(())
    }

    // Protect the remainder of every admitted prompt. A growing decoder
    // can use spare pages, but cannot consume another prompt's reservation.
    // Older lanes have first access when only one more page fits.
    fn runnable(&self) -> [bool; MAX_LANES] {
        let mut ready = [false; MAX_LANES];
        let mut room = self.room;
        let sizes = capacity::Footprint::new(self.device.as_ref().unwrap().geom, self.spill);
        for lane in &self.active {
            if !room.reserve(sizes.pages(lane.pos.max(lane.req.input))) {
                // A single request is already checked against the model plan.
                // Its physical allocations are checked by reserve().
                room = capacity::Room { memory: 0, disk: 0 };
                break;
            }
        }
        for (i, lane) in self.active.iter().enumerate() {
            ready[i] = lane.ready()
                && (self.active.len() == 1
                    || !lane.decoding()
                    || room.reserve(sizes.growth(lane.pos, lane.remaining())));
        }
        ready
    }

    fn reserve(&mut self, i: usize, n: usize) -> Result<bool> {
        let lane = &mut self.active[i];
        lane.state.expire(lane.pos);
        let bytes = lane.growth(n);
        let gpu = &self.gpu;
        if self.spill {
            if let Err(e) = self.cache.evict_history(gpu, &mut lane.state, lane.pos) {
                lane.error = Some(format!("{e:#}"));
                return Ok(false);
            }
        }
        if !self.cache.reserve(gpu, bytes) {
            self.spare.clear();
            // Optional reply checkpoints and pending cache writers can
            // still pin evicted pages. Free those before failing a job.
            if !self.cache.reserve(gpu, bytes) {
                for active in &mut self.active {
                    active.reply = reply::Reply::default();
                }
                self.cache.pump(true)?;
            }
            if !self.cache.reserve(gpu, bytes) {
                self.active[i].error = Some("KV cache exhausted the Metal memory budget".into());
                return Ok(false);
            }
        }
        let lane = &mut self.active[i];
        lane.state.reserve(gpu, lane.pos, n)?;
        Ok(true)
    }

    fn prompt(&mut self, ids: Vec<(usize, usize)>) -> Result<()> {
        let mut chunks = Vec::with_capacity(ids.len());
        for (id, n) in ids {
            // A sliding layer can release much of its old window at the
            // start of this command. Reserve the mandatory rows up to
            // the first mark before pricing the optional suffix.
            let lane = &self.active[id];
            let required = if lane.state.geom.sliding > 0 {
                n.min(lane.boundary() - lane.pos)
            } else {
                0
            };
            if required > 0 && !self.reserve(id, required)? {
                continue;
            }
            let lane = &mut self.active[id];
            let free = self
                .gpu
                .memory
                .budget
                .saturating_sub(self.gpu.memory.used.get());
            let n = lane.prompt_rows(n, free);
            if n > required && !self.reserve(id, n)? {
                continue;
            }
            let lane = &self.active[id];
            let mark = lane.boundary();
            let capture = if !lane.marks.is_empty()
                && mark <= lane.pos + n
                && self.cache.reserve(&self.gpu, lane.checkpoint_bytes())
            {
                Some((
                    mark - lane.pos,
                    lane.state.capture(&self.gpu, lane.pos, mark)?,
                ))
            } else {
                None
            };
            chunks.push(Chunk {
                id,
                rows: n,
                capture,
            });
        }
        if !chunks.is_empty() {
            let ticket = self
                .device
                .as_mut()
                .unwrap()
                .prefill(&self.active, &chunks)?;
            self.counters.width = self.counters.width.max(chunks.len() as u32);
            self.counters.prefill += 1;
            self.command = Some(Command::Prompt(ticket, chunks));
        }
        Ok(())
    }

    fn complete_prompt(&mut self, chunks: Vec<Chunk>) -> Result<()> {
        let mut row = 0;
        for chunk in chunks {
            let lane = &mut self.active[chunk.id];
            lane.restore = false;
            lane.pos += chunk.rows;
            lane.state.advance(0);
            if let Some((_, snap)) = chunk.capture {
                let snap = snap.pack(&self.gpu, lane.state.geom)?;
                let at = lane.boundary();
                self.cache.publish(&lane.req, at, snap);
                lane.prompt_space.checkpoint =
                    at > lane.job().head as usize && lane.marks.len() > 1;
            }
            if lane.marks.front().is_some_and(|&m| m <= lane.pos) {
                lane.marks.pop_front();
            }
            if lane.job().progress {
                self.events.push(Signal {
                    count: lane.pos as u32,
                    ..lane.req.signal(SignalKind::Progress)
                });
            }
            if lane.decoding() {
                lane.dedup += self.cache.publish_tail(&lane.req, &mut lane.state);
                let token = self
                    .device
                    .as_ref()
                    .unwrap()
                    .sampler
                    .selected
                    .get::<u32>(row);
                row += 1;
                if lane.ready() && !lane.req.expired() {
                    if let Err(e) = lane.select(&[token], 0, &mut self.events) {
                        lane.error = Some(e.to_string());
                    }
                }
            }
        }
        Ok(())
    }

    fn propose(&mut self, ids: Vec<usize>) -> Result<()> {
        let since = Instant::now();
        let chains = ids
            .iter()
            .map(|&i| self.budget.chain(&self.active[i]))
            .collect::<Vec<_>>();
        let (n, bound, floor) = self.budget.choose(&self.active, &ids, &chains);
        for &i in &ids {
            if !self.reserve(i, bound)? {
                return Ok(());
            }
        }
        let width = ids.len();
        let most = bound.min(n - width + 1);
        for &i in &ids {
            let l = &mut self.active[i];
            let reach = most.min(l.remaining());
            l.reply.prepare(&self.gpu, &l.state, l.pos, reach);
        }
        let (neural, ahead) = self.budget.drafts(&self.active, &ids, &chains, n, bound);
        let mut step = Step {
            neural,
            ahead,
            ids,
            n,
            bound,
            floor,
            chains,
            since,
            encoded: None,
        };
        self.command = Some(
            match self
                .device
                .as_mut()
                .unwrap()
                .propose(&self.active, &mut step)?
            {
                Issued::Draft(ticket) => Command::Draft(ticket, step),
                Issued::Verify(ticket) => {
                    self.counters.decode += 1;
                    Command::Verify(ticket, step)
                }
            },
        );
        self.counters.width = self.counters.width.max(width as u32);
        Ok(())
    }

    fn drafted(&mut self, step: Step) -> Result<()> {
        let device = self.device.as_ref().unwrap();
        let mut waiting = false;
        for (i, &id) in step.ids.iter().enumerate() {
            let lane = &mut self.active[id];
            if lane.job().constrained && lane.ready() && !lane.req.expired() {
                let (first, n) = device.rows(i, &step)?;
                let mut ids = vec![0u32; n];
                device.storage.ids.at(first * 4).read(&mut ids);
                let mut parents = vec![u32::MAX; n];
                for (row, parent) in parents.iter_mut().enumerate().skip(1) {
                    *parent = device.storage.tree.get::<SplashTreeRow>(first + row).parent as u32;
                }
                self.events.push(lane.ask(ids, parents));
                waiting = true;
            }
        }
        if waiting {
            self.command = Some(Command::Wait(step));
        } else {
            self.verify(step)?;
        }
        Ok(())
    }

    fn verify(&mut self, mut step: Step) -> Result<()> {
        if step
            .ids
            .iter()
            .any(|&id| self.active[id].ready() && !self.active[id].req.expired())
        {
            let ticket = self
                .device
                .as_mut()
                .unwrap()
                .verify(&self.active, &mut step)?;
            self.command = Some(Command::Verify(ticket, step));
            self.counters.decode += 1;
        }
        Ok(())
    }

    fn complete_step(&mut self, step: Step) -> Result<()> {
        let device = self.device.as_ref().unwrap();
        let elapsed = step.since.elapsed().as_secs_f64() * 1000.;
        let count = step.ids.len();
        let block = if step.neural {
            device.draft.block(&device.work, count)
        } else {
            0
        };
        let mut laid = 0;
        let mut tokens = 0;
        let mut passes = 0.;
        let mut constrained = false;
        // Read back the whole batch before training. A cancelled lane
        // or an invalid selection must not partially train the model of
        // acceptance, even if the other requests can still make progress.
        let mut selections = Vec::with_capacity(count);
        for (i, &id) in step.ids.iter().enumerate() {
            let l = &mut self.active[id];
            if !l.ready() || l.req.expired() {
                continue;
            }
            let result = device.selection(i, &step, l.remaining())?;
            if result.ids[..result.kept]
                .iter()
                .any(|&t| t as usize >= device.geom.model.tokens())
            {
                l.error = Some("no finite admissible token".into());
                continue;
            }
            selections.push(result);
        }
        let mut committed = selections.len() == count;
        let mut profiles = [false; 2];
        for result in selections {
            let i = result.lane;
            let l = &mut self.active[step.ids[i]];
            let chain = &step.chains[i];
            if committed {
                self.budget
                    .observe(l, &device.draft, chain, &result, block, &mut profiles);
            }
            let device::Selection {
                rows,
                path,
                accepted,
                kept,
                ids,
                ..
            } = result;
            laid += rows;
            passes += rows.div_ceil(8) as f64 * l.pos as f64 / 1000.;
            constrained |= l.job().constrained;
            tokens += kept;
            let selected = &ids[..kept];
            let drafted = (rows.min(l.remaining()) - 1).saturating_sub(chain.replaced);
            l.drafted += drafted as u32;
            l.accepted += accepted.min(kept - 1).saturating_sub(chain.replaced) as u32;
            l.cycles += u32::from(drafted != 0);
            l.reply.commit(&l.state, l.pos, kept);
            if let Err(e) = l.select(selected, path, &mut self.events) {
                committed = false;
                l.error = Some(e.to_string());
            }
        }
        if committed {
            self.budget.record(budget::Cycle {
                width: count,
                profiles,
                neural: step.neural,
                planned: step.n,
                rows: laid,
                cap: step.bound,
                passes,
                constrained,
                tokens,
                ms: elapsed,
            });
        }
        Ok(())
    }

    fn tick(&mut self) -> Result<f64> {
        if let Some(cmd) = &self.command {
            match cmd {
                Command::Wait(step) => {
                    if step
                        .ids
                        .iter()
                        .any(|&i| self.active[i].awaiting > 0 && !self.active[i].req.expired())
                    {
                        return Ok(100.);
                    }
                }
                Command::Prompt(t, _) | Command::Draft(t, _) | Command::Verify(t, _) => {
                    if !t.ready()? {
                        return Ok(100.);
                    }
                }
            }
            match self.command.take().unwrap() {
                Command::Prompt(_, chunks) => self.complete_prompt(chunks)?,
                Command::Draft(_, step) => self.drafted(step)?,
                Command::Wait(step) => self.verify(step)?,
                Command::Verify(_, step) => self.complete_step(step)?,
            }
            if self.command.is_some() {
                return Ok(if self.events.is_empty() { 100. } else { 0. });
            }
            let elapsed = self.last_launch.elapsed();
            self.scheduler.completed(elapsed, self.options.decode_share);
            let duration = elapsed.as_secs_f64();
            if self.options.gpu_share < 100 {
                self.next_gpu = Instant::now()
                    + Duration::from_secs_f64(
                        duration * (100. / self.options.gpu_share as f64 - 1.),
                    );
            }
        }
        self.reap();
        if self.control.elapsed() >= Duration::from_millis(500) {
            self.control = Instant::now();
            let pressure = self.gpu.pressure();
            if pressure != Pressure::Normal {
                if let Some(device) = &mut self.device {
                    device.residency.take();
                }
                self.spare.clear();
                // During a warning shed idle lanes, explicit residency and
                // older cached turns first. Keep a bounded prefix working
                // set between consecutive requests. A critical notification
                // or an idle worker can release all reclaimable memory.
                let idle = self.active.is_empty() && self.pending.is_empty();
                let release_all = pressure == Pressure::Critical
                    || (idle && self.last_idle.elapsed() >= Duration::from_secs(1));
                self.cache.trim(if release_all {
                    0
                } else {
                    self.gpu.memory.budget / 16
                });
                if idle && release_all {
                    self.release();
                }
            } else if let Some(set) = self.device.as_ref().and_then(|d| d.residency.as_ref()) {
                set.renew();
            }
        }
        if !self.events.is_empty() {
            return Ok(0.);
        }
        self.admit()?;
        if !self.events.is_empty() {
            return Ok(0.);
        }
        if self.active.is_empty() {
            if self.device.is_some() {
                let remaining =
                    self.options.idle_release_secs - self.last_idle.elapsed().as_secs_f64();
                if remaining <= 0. {
                    self.release();
                } else {
                    return Ok((remaining * 1e3).min(500.));
                }
            }
            return Ok(500.);
        }
        if self.next_gpu > Instant::now() {
            return Ok(self
                .next_gpu
                .saturating_duration_since(Instant::now())
                .as_secs_f64()
                * 1e3);
        }
        let now = Instant::now();
        let runnable = self.runnable();
        if !runnable.contains(&true) && self.active.iter().all(Lane::ready) {
            // Every decoder is at the physical context limit. Release one
            // lane with a length finish rather than deadlocking the batch.
            let lane = self
                .active
                .iter_mut()
                .max_by_key(|l| l.job().priority)
                .unwrap();
            lane.finished = Some(1);
            return Ok(0.);
        }
        let ready = self
            .active
            .iter()
            .enumerate()
            .filter(|(id, _)| runnable[*id])
            .map(|(id, l)| Ready {
                id,
                priority: l.job().priority,
                waiting: now.duration_since(l.req.enqueued),
                left: l.req.input.saturating_sub(l.pos),
            });
        self.last_launch = now;
        match self.scheduler.plan(ready, self.options.long_share) {
            Plan::Prompt(chunks) => self.prompt(chunks)?,
            Plan::Decode(ids) => self.propose(ids)?,
            Plan::Idle => return Ok(100.),
        }
        Ok(if self.command.is_some() { 100. } else { 0. })
    }
}
