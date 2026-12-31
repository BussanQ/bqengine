//! One GPU queue, one set of scratch buffers, and independent request state.
//! No command borrows CPU memory after encoding. A completion ticket protects
//! resources reached via Metal GPU address tables.
mod warm;
use super::{budget::Chain, capacity::Footprint, request::Lane};
use crate::{
    descriptor::Descriptor,
    gpu::{Compute, Encoded, Gpu, Ticket},
    ops::{Draft, Hybrid, Inkling, Muse, Nemo, Proposal, Qwen, Sampler, Work},
    state::{Batch, Geometry, Sequence, Snapshot, Storage, VERIFY, WINDOW},
    weights::{self, Model, Source},
    Options,
};
use anyhow::{ensure, Result};
use bq_core::Family;
use std::{path::Path, rc::Rc, time::Instant};

pub(super) struct Chunk {
    pub id: usize,
    pub rows: usize,
    pub capture: Option<(usize, Snapshot)>,
}
pub(super) enum Issued {
    Draft(Ticket),
    Verify(Ticket),
}
pub(super) struct Step {
    pub ids: Vec<usize>,
    pub chains: Vec<Chain>,
    pub n: usize,
    pub bound: usize,
    pub floor: f32,
    pub neural: bool,
    pub ahead: bool,
    pub since: Instant,
    pub encoded: Option<Encoded>,
}

pub(super) struct Selection {
    pub lane: usize,
    pub rows: usize,
    pub path: u32,
    pub accepted: usize,
    pub kept: usize,
    pub ids: [u32; VERIFY],
}

enum Target {
    Inkling(Box<Inkling>),
    Qwen(Box<Qwen>),
    Hybrid(Box<Hybrid>),
    Muse(Box<Muse>),
    Nemo(Box<Nemo>),
}
struct Ahead {
    lanes: Vec<(u64, u64, usize)>,
    ticket: Ticket,
}

pub(super) struct Device {
    // This command uses a separate address table, so encoding the next
    // step never changes ring pointers the GPU may still be reading.
    ahead: Option<Ahead>,
    ahead_storage: Storage,
    pub residency: Option<crate::gpu::Residency>,
    pub experts: Option<Rc<weights::experts::Stats>>,
    pub gpu: Rc<Gpu>,
    pub vision: Option<crate::vision::Vision>,
    pub storage: Storage,
    pub work: Work,
    model: Model,
    target: Target,
    pub draft: Draft,
    pub sampler: Sampler,
    pub geom: Geometry,
}

impl Device {
    pub fn new(o: &Options, d: &Descriptor, existing: Option<Rc<Gpu>>) -> Result<Self> {
        let root = Path::new(&o.root);
        let lanes = o.lanes as usize;
        let context = if o.context == 0 {
            d.shape.native
        } else {
            o.context
        } as usize;
        let mut geom = Geometry::new(d, o.kv, o.bf16_state)?;
        geom.compact = !o.exact && geom.gdn != 0;
        let t = Rc::new(Source::target(root, d.target == "gguf", d.shape)?);
        let draft = Source::open(&root.join("draft"), false)?;
        let target_plan = weights::target(&t, d.shape)?;
        let draft_plan = weights::draft(&draft, d.shape, &d.draft)?;
        // The image tower has its own weight plan and trellis kernels use
        // a distinct format namespace. Keep the full library for those paths.
        let formats = if d.vision == "none" && !d.trellis {
            let mut set = [false; weights::FORMATS.len()];
            target_plan.projection_formats(o.quantize_f16, &mut set)?;
            draft_plan.projection_formats(false, &mut set)?;
            Some(set)
        } else {
            None
        };
        let gpu = if let Some(gpu) = existing {
            ensure!(
                formats == gpu.formats,
                "projection formats changed during idle release"
            );
            gpu
        } else {
            let mut gpu = Gpu::configured(o.memory, Some((d.shape, d.trellis)), formats)?;
            gpu.reserve_runtime()?;
            Rc::new(gpu)
        };
        let loading = gpu.loading();
        let draft = Draft::new(&gpu, d, draft_plan.upload(&gpu, false)?, lanes)?;
        let mut work = Work::new(&gpu, d, lanes)?;
        work.linear.configure(&gpu, d.shape.family, o.activations)?;
        if let Some(rotation) = &target_plan.rotation {
            geom.tiled_heads = false;
            work.linear.prepare_rotation(&gpu, rotation.width())?;
        }
        let storage = Storage::new(&gpu)?;
        let sampler = Sampler::new(&gpu, d.shape, lanes)?;
        // Give the first 64K of automatic context priority over expert
        // slots. On smaller devices keep the minimum viable expert store.
        let sizes = Footprint::new(geom, false);
        let floor = sizes.pages(context.min(512)).memory;
        let reserve = geom.lane_bytes() * lanes + floor + (640 << 20);
        let preferred = if o.context == 0 {
            sizes.pages(context.min(64 * 1024)).memory - floor
        } else {
            0
        };
        let stores = target_plan.stores(&gpu, d.shape, t.clone(), o, reserve, preferred)?;
        let experts = stores.as_ref().map(|s| s.stats.clone());
        let mut model = target_plan.load(&gpu, o.quantize_f16, stores)?;
        let adapter = weights::adapter::attach(
            &gpu,
            &root.join("lora"),
            d.shape,
            geom.tiled_heads,
            &mut model,
        )?;
        drop(target_plan);
        work.linear.adapter(&gpu, &adapter, d.shape)?;
        let target = match d.shape.family {
            Family::Inkling => Target::Inkling(Box::new(Inkling::new(&gpu, lanes, &work)?)),
            Family::Qwen4 | Family::FlashNext => Target::Qwen(Box::new(
                Qwen::new(&gpu, geom, t, lanes, context, o.ple_bytes, &work)?.adapter(
                    &gpu,
                    &o.loop_adapter,
                    d.repeat.as_ref(),
                    d.shape.hidden,
                )?,
            )),
            Family::Qwen38 | Family::Qwen36Moe | Family::Qwen35Moe | Family::Flint => {
                Target::Hybrid(Box::new(Hybrid::new(&gpu, geom, lanes)?))
            }
            Family::Muse => Target::Muse(Box::new(Muse::new(&gpu, d.shape, lanes, &model.head)?)),
            Family::Nemo => Target::Nemo(Box::new(Nemo::new(&gpu, &model, lanes)?)),
        };
        let vision = crate::vision::Vision::open(&gpu, d, o)?;
        Ok(Self {
            ahead: None,
            ahead_storage: Storage::new(&gpu)?,
            residency: loading.finish(),
            experts,
            gpu,
            storage,
            work,
            model,
            target,
            draft,
            sampler,
            geom,
            vision,
        })
    }

    pub fn configure_pager(
        &mut self,
        o: &Options,
        room: usize,
        wanted: usize,
        resident: usize,
    ) -> Result<usize> {
        use crate::state::{
            cold::{DENSE, RECENT},
            CHUNK, PAGE,
        };
        let Target::Qwen(q) = &mut self.target else {
            return Ok(0);
        };
        let g = self.geom;
        let kept = DENSE + RECENT;
        let runway = (kept + CHUNK / PAGE + 2) * g.base_bytes().next_multiple_of(16384);
        let disk = (o.disk / g.spill_bytes()) as usize;
        let requested = (o.sparse_kv_bytes as usize) / g.layer_page;
        let mut pages = wanted.saturating_sub(kept).min(disk);
        let available = room.saturating_sub(runway);
        while pages > 0 && (o.spill || pages + kept > resident) {
            let slots = Qwen::staging_slots(pages).max(requested);
            let needed = slots
                .saturating_mul(g.layer_page)
                .saturating_add(pages * g.index_bytes());
            if needed <= available {
                ensure!(
                    o.sparse_kv_bytes == 0 || requested >= Qwen::staging_slots(pages),
                    "sparse KV cache needs at least {} bytes",
                    Qwen::staging_slots(pages) * g.layer_page
                );
                q.configure_pager(&self.gpu, g, slots)?;
                return Ok(pages + kept);
            }
            pages -= 1;
        }
        Ok(0)
    }

    pub fn totals(&self, out: &mut crate::Counters) {
        if let Target::Qwen(q) = &self.target {
            out.ple_hits += q.ple.hits;
            out.ple_reads += q.ple.reads;
        }
        if let Some(stats) = &self.experts {
            let (hits, reads) = stats.counters();
            out.expert_hits += hits;
            out.expert_reads += reads;
        }
    }

    fn stage(
        &mut self,
        b: &Batch<'_>,
        active: &[Lane],
        ids: impl Iterator<Item = usize>,
        xyz: Option<&[[u32; 3]]>,
    ) -> Result<()> {
        if let Target::Qwen(q) = &mut self.target {
            let history = ids.map(|i| active[i].history()).collect::<Vec<_>>();
            q.stage(b, &history, xyz)?;
        }
        Ok(())
    }

    fn forward(
        &self,
        p: &mut Compute<'_>,
        b: &Batch<'_>,
        embed: Option<&crate::gpu::Buf>,
    ) -> Result<()> {
        self.work.linear.target(b.decode, || match &self.target {
            Target::Nemo(t) => t.forward(p, &self.work, &self.model, b, embed),
            Target::Muse(t) => t.forward(p, &self.work, &self.model, b, embed),
            Target::Hybrid(t) => t.forward(p, &self.work, &self.model, b, embed),
            Target::Inkling(t) => t.forward(p, &self.work, &self.model, b, embed),
            Target::Qwen(t) => t.forward(p, &self.work, &self.model, b, embed),
        })
    }

    pub fn prefill(&mut self, active: &[Lane], chunks: &[Chunk]) -> Result<Ticket> {
        self.ahead.take();
        let mut seq = Vec::with_capacity(chunks.len());
        let (mut n, mut bound) = (0, 0);
        let mut last = Vec::with_capacity(chunks.len());
        let mut policies = Vec::with_capacity(chunks.len());
        for c in chunks {
            let lane = &active[c.id];
            let end = lane.pos + c.rows;
            self.storage
                .ids
                .write_at(n * 4, &lane.job().prompt[lane.pos..end]);
            if end == lane.prefill_end && !lane.replaying {
                last.push(n + c.rows - 1);
                policies.push(lane.policy());
            }
            seq.push(Sequence {
                state: &lane.state,
                pos: lane.pos,
                first: n,
                rows: c.rows,
                capture: c.capture.as_ref().map(|(at, s)| (*at, s)),
                rotary: lane.rotary(),
            });
            n += c.rows;
            bound = bound.max(c.rows);
        }
        let mut b = self.storage.batch(seq, false, n, bound);
        if let [chunk] = chunks {
            let l = &active[chunk.id];
            b.skip = l.boundary().saturating_sub(WINDOW + l.pos).min(n);
        }
        let visual = chunks.iter().any(|c| !active[c.id].images.is_empty());
        let xyz = visual.then(|| {
            chunks
                .iter()
                .flat_map(|c| {
                    let l = &active[c.id];
                    (l.pos..l.pos + c.rows).map(|at| {
                        crate::vision::position(self.geom.model.family, &l.job().images, at)
                    })
                })
                .collect::<Vec<_>>()
        });
        self.stage(&b, active, chunks.iter().map(|c| c.id), xyz.as_deref())?;
        let w = &self.work;
        self.gpu.submit(|p| {
            if self.experts.is_some() || b.spilled() {
                p.enable_streaming();
            }
            b.declare(p);
            for c in chunks {
                let lane = &active[c.id];
                if lane.restore && lane.boundary() - lane.pos < WINDOW {
                    self.draft.restore(p, w, &lane.state, lane.pos)?;
                }
            }
            w.rope.prefill(p, &b, xyz.as_deref())?;
            if visual {
                let head = &self.model.head;
                match &self.target {
                    Target::Inkling(t) => t.embed(p, w, head, &b.ids, n, &w.branch)?,
                    _ => crate::ops::Linear::embed(p, &head["embedding"], &b.ids, &w.branch, n)?,
                }
                for (chunk, s) in chunks.iter().zip(&b.seq) {
                    let l = &active[chunk.id];
                    for (im, embed) in l.job().images.iter().zip(&l.images) {
                        let breaks = self.geom.model.family == Family::Nemo;
                        for (src, dst, count) in
                            crate::vision::runs(im, breaks, s.pos, s.pos + s.rows)
                        {
                            let width = w.hidden_size as u32;
                            crate::ops::copy_rows(
                                p,
                                embed,
                                &w.branch,
                                crate::abi::RowCopyParams {
                                    rows: count as u32,
                                    width,
                                    source_row: src as u32,
                                    source_stride: width,
                                    destination_row: (s.first + dst) as u32,
                                    destination_stride: width,
                                    ..Default::default()
                                },
                            )?;
                        }
                    }
                }
            }
            self.forward(p, &b, visual.then_some(&w.branch))?;
            self.draft.prefill(p, w, &b)?;
            if !last.is_empty() {
                w.last_rows(p, &last)?;
                w.project_head(p, &self.model.head, last.len(), &w.head)?;
                self.sampler.first(p, &self.storage, &w.logits, &policies)?;
            }
            Ok(())
        })
    }

    fn batch<'a>(&self, active: &'a [Lane], step: &Step) -> Batch<'a> {
        let lanes = step
            .ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let l = &active[id];
                Sequence {
                    state: &l.state,
                    pos: l.pos,
                    rows: step.bound,
                    first: i * step.bound,
                    capture: None,
                    rotary: l.rotary(),
                }
            })
            .collect();
        self.storage
            .tree_batch(lanes, step.n, step.bound, step.encoded.is_none())
    }

    pub fn propose(&mut self, active: &[Lane], step: &mut Step) -> Result<Issued> {
        let previous = self.ahead.take().filter(|a| {
            a.lanes.len() == step.ids.len()
                && a.lanes.iter().zip(&step.ids).enumerate().all(
                    |(i, (&(id, ring, prev), &index))| {
                        let l = &active[index];
                        l.job().id == id
                            && l.state.draft.address() == ring
                            && prev + self.sampler.retained.get::<u32>(i) as usize == l.pos
                    },
                )
        });
        let b = self.batch(active, step);
        let proposals = step
            .ids
            .iter()
            .zip(&step.chains)
            .map(|(&id, c)| {
                let l = &active[id];
                let policy = l.policy();
                Proposal {
                    anchor: l.anchor(),
                    history: l.history(),
                    depth: c.depth,
                    forced: c.forced,
                    chain: &c.tokens,
                    rates: &c.rates,
                    chances: &c.chances,
                    calibration: c.calibration,
                    temperature: if policy.samples() {
                        l.job().temperature
                    } else {
                        0.
                    },
                    noise: if policy.samples() { policy.noise() } else { 0 },
                }
            })
            .collect::<Vec<_>>();
        let independent = self.experts.is_none()
            && !b.spilled()
            && step.ids.iter().all(|&i| !active[i].job().constrained);
        // Without a grammar callback or a PLE page lookup the verifier
        // consumes the GPU's tree directly in the same command buffer.
        let direct = independent && !matches!(&self.target,Target::Qwen(q) if !q.ple.resident);
        if direct && self.geom.model.hyper() {
            self.stage(&b, active, step.ids.iter().copied(), None)?;
        }
        let proposal = self.gpu.submit(|p| {
            if !step.neural {
                self.draft.copy_only(
                    p,
                    &self.work,
                    &b,
                    &proposals,
                    step.floor,
                    previous.is_some(),
                )?;
            } else if previous.is_some() {
                self.draft
                    .select(p, &self.work, &self.model.head, &b, &proposals, step.floor)?;
            } else {
                for s in &b.seq {
                    p.use_buffer(&s.state.draft, false);
                }
                self.draft
                    .propose(p, &self.work, &self.model.head, &b, &proposals, step.floor)?;
            }
            if direct {
                // On the first step there is no draft already in flight.
                // Issue its transformer now while encoding the verifier.
                if previous.is_none() && step.neural {
                    p.submit_prefix()?;
                }
                self.target_step(p, active, step, &b)?;
            }
            Ok(())
        })?;
        // The proposal writes token ids, lane offsets and tree parents.
        // They are kernel inputs, not host parameters. Encode the verifier
        // while it runs, and bind the staged PLE rows only on completion.
        if independent && !direct {
            step.encoded = Some(self.gpu.encode(|p| {
                p.overlap_host_read();
                self.target_step(p, active, step, &b)
            })?);
        }
        // The same queue orders the ahead and selection passes. Check
        // errors only after issuing useful work for the following pass.
        if let Some(a) = previous {
            a.ticket.finish()?;
        }
        if direct {
            self.queue_next(active, step, b)?;
            Ok(Issued::Verify(proposal))
        } else {
            Ok(Issued::Draft(proposal))
        }
    }

    pub fn verify(&mut self, active: &[Lane], step: &mut Step) -> Result<Ticket> {
        // The planned width selects the target kernels. The layout
        // restricts attention, sampling and KV updates to real rows.
        let b = self.batch(active, step);
        self.stage(&b, active, step.ids.iter().copied(), None)?;
        let encoded = match step.encoded.take() {
            Some(cmd) => cmd,
            None => self.encode_target(active, step, &b)?,
        };
        let ticket = encoded.submit();
        self.queue_next(active, step, b)?;
        Ok(ticket)
    }

    fn queue_next(&mut self, active: &[Lane], step: &Step, b: Batch<'_>) -> Result<()> {
        if step.ahead {
            let mut next = self.ahead_storage.batch(b.seq, true, step.n, step.bound);
            next.layout = self.storage.layout.clone();
            let lanes = step
                .ids
                .iter()
                .map(|&i| {
                    let l = &active[i];
                    (l.job().id, l.state.draft.address(), l.pos)
                })
                .collect();
            let ticket = self.gpu.submit(|p| {
                for s in &next.seq {
                    p.use_buffer(&s.state.draft, false);
                }
                self.draft
                    .ahead(p, &self.work, &self.model.head, &next, &self.sampler)
            })?;
            self.ahead = Some(Ahead { lanes, ticket });
        }
        Ok(())
    }

    fn encode_target(&self, active: &[Lane], step: &Step, b: &Batch<'_>) -> Result<Encoded> {
        self.gpu.encode(|p| self.target_step(p, active, step, b))
    }
    fn target_step(
        &self,
        p: &mut Compute<'_>,
        active: &[Lane],
        step: &Step,
        b: &Batch<'_>,
    ) -> Result<()> {
        let policies = step
            .ids
            .iter()
            .map(|&i| active[i].policy())
            .collect::<Vec<_>>();
        let w = &self.work;
        if self.experts.is_some() || b.spilled() {
            p.enable_streaming();
        }
        b.declare(p);
        w.rope.tree(p, b)?;
        self.forward(p, b, None)?;
        w.project_head(p, &self.model.head, b.n, &w.final_rows)?;
        self.sampler
            .verify(p, &self.storage, &w.logits, b, &policies)?;
        b.commit_kv(p)?;
        match &self.target {
            Target::Inkling(t) => t.commit(p, b)?,
            Target::Qwen(t) => t.commit(p, b)?,
            Target::Hybrid(_) | Target::Muse(_) | Target::Nemo(_) => {}
        }
        self.draft.commit(p, w, b)?;
        for (i, &id) in step.ids.iter().enumerate() {
            if let Some((rows, snapshot)) = active[id].reply.planned() {
                self.fold(p, &crate::ops::Fold::new(b, i, rows, snapshot))?;
            }
        }
        Ok(())
    }

    fn fold(&self, p: &mut Compute<'_>, f: &crate::ops::Fold<'_>) -> Result<()> {
        f.recurrent(p)?;
        match &self.target {
            Target::Inkling(t) => t.fold(p, f)?,
            Target::Qwen(t) => t.fold(p, f)?,
            _ => {}
        }
        self.draft.fold(p, &self.work, f)
    }

    pub fn rows(&self, i: usize, step: &Step) -> Result<(usize, usize)> {
        let rows = self.storage.layout.get::<crate::abi::SplashLaneRows>(i);
        let (first, n) = (rows.first as usize, rows.rows as usize);
        ensure!(
            (1..=step.bound).contains(&n) && first + n <= step.n,
            "invalid proposal layout"
        );
        Ok((first, n))
    }

    pub fn selection(&self, lane: usize, step: &Step, remaining: usize) -> Result<Selection> {
        let (first, rows) = self.rows(lane, step)?;
        let kept = self.sampler.retained.get::<u32>(lane) as usize;
        let path = self.storage.paths.get::<u32>(lane);
        let accepted = self.sampler.accepted.get::<u32>(lane) as usize;
        ensure!(
            kept > 0
                && kept <= remaining.min(rows)
                && path & 1 != 0
                && path >> rows == 0
                && path.count_ones() as usize == kept
                && accepted <= kept
                && accepted < rows,
            "invalid retained verification path"
        );
        let mut ids = [0; VERIFY];
        self.sampler.selected.at(first * 4).read(&mut ids[..kept]);
        Ok(Selection {
            lane,
            rows,
            path,
            accepted,
            kept,
            ids,
        })
    }
}
