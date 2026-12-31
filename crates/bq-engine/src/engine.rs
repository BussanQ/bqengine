use super::*;
use crate::{decode::Decoder, graph::Graph};
use anyhow::{ensure, Context, Result};
use bq_hub::{text_path, Assembly, TokenizerSource};
use bq_models::{Image, Info, Job};
use bq_sampling::{Factory, Plan};
use bq_scheduler::Scheduler;
use bq_tokenizer::{Codec, Rendered};
use bq_vision::{Embeddings, Prepared};
use sha2::{Digest, Sha256};
use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};

/// Identifies and validates the model without creating a Metal device.
/// It can render prompts, tokenize and count before GPU allocation.
pub struct Model {
    config: Config,
    assembly: Assembly,
    frontend: Arc<Frontend>,
}

struct Frontend {
    info: Info,
    codec: Arc<Codec>,
    grammar: Mutex<Option<Arc<Factory>>>,
    media: MediaLimits,
}

pub(crate) struct Pending {
    pub turn: Option<bq_tokenizer::OpenTurn>,
    pub job: Job,
    pub decoder: Decoder,
}

fn thinking_prefix(codec: &Codec, text: &str) -> Result<Vec<u32>> {
    let prefix = text
        .strip_suffix("</think>")
        .context("expected </think> at the end of thinking_end_text")?;
    let ids = codec.encode(prefix)?;
    ensure!(
        !ids.iter()
            .any(|&id| codec.is_control(id) || codec.is_stop(id)),
        "unexpected control token in thinking end text"
    );
    ensure!(ids.len() < 64, "thinking end text exceeds 64 tokens");
    Ok(ids)
}

impl Model {
    pub fn validate_thinking_end(&self, text: &str) -> Result<()> {
        thinking_prefix(&self.frontend.codec, text).map(|_| ())
    }

    pub fn prepare(config: Config) -> Result<Self> {
        config.validate()?;
        let assembly = config.files.resolve()?;
        let info = bq_models::inspect(
            text_path(assembly.root())?,
            assembly
                .loop_adapter
                .as_deref()
                .map(text_path)
                .transpose()?
                .unwrap_or(""),
            config.context,
        )
        .context("validating model and draft")?;
        ensure!(
            assembly.family.name() == info.family,
            "model family changed during resolution"
        );
        let mut codec = match &assembly.tokenizer {
            TokenizerSource::Gguf(path) => {
                Codec::gguf(&bq_formats::Gguf::open(path)?, assembly.family, &info.stops)?
            }
            TokenizerSource::Directory(dir) => Codec::directory(dir, assembly.family, &info.stops)?,
        };
        ensure!(
            codec.vocab_size() <= info.vocabulary as usize,
            "tokenizer exceeds model vocabulary"
        );
        if let Some(path) = &config.chat_template_file {
            ensure!(
                path.metadata()?.len() <= 2 << 20,
                "chat template exceeds 2 MiB"
            );
            codec.set_chat_template(&std::fs::read_to_string(path)?)?;
        }
        codec.configure_prompt_cache(info.context as usize, config.lanes as usize);
        let frontend = Arc::new(Frontend {
            info,
            codec: Arc::new(codec),
            grammar: Mutex::new(None),
            media: config.media,
        });
        Ok(Self {
            config,
            assembly,
            frontend,
        })
    }
    pub fn name(&self) -> &str {
        &self.frontend.info.name
    }
    pub fn family(&self) -> Family {
        self.assembly.family
    }
    pub fn draft(&self) -> &Path {
        &self.assembly.draft
    }
    pub fn format(&self) -> &str {
        self.assembly.format
    }
    /// The declared encoding may have per-layer overrides.
    pub fn encoding(&self) -> &str {
        &self.assembly.encoding
    }
    pub fn vision(&self) -> bool {
        self.frontend.info.vision
    }
    pub fn vocabulary(&self) -> u32 {
        self.frontend.info.vocabulary
    }
    pub fn max_context(&self) -> u32 {
        self.frontend.info.context
    }
    pub fn tokenize(&self, r: &Request) -> Result<Vec<u32>> {
        self.frontend.tokenize(r)
    }
    pub fn count(&self, r: &Request) -> Result<usize> {
        Ok(self.tokenize(r)?.len())
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.frontend.codec.decode(ids)
    }
    /// Plan target, projector and draft tensor layouts on the CPU. No kernels
    /// are compiled and no Metal allocations are made by this check.
    pub fn check_weights(&self) -> Result<()> {
        bq_models::check_files(
            text_path(self.assembly.root())?,
            &self.assembly.graph_format,
            &self.assembly.vision,
            true,
        )
        .context("checking tensor names, shapes and formats")
    }
    pub fn load(self) -> Result<Engine> {
        self.check_weights()?;
        let opts = self.config.options(&self.assembly)?;
        let frontend = self.frontend;
        let codec = frontend.codec.clone();
        let (scheduler, context) = Scheduler::start(self.config.queue, move |worker| {
            let graph = Graph::open(self.assembly, opts, codec)?;
            let context = graph.context();
            worker.run(graph, context)
        })?;
        Ok(Engine {
            scheduler,
            frontend,
            context,
        })
    }
}

fn resolve_output_limit(r: &mut Request, prompt: usize, context: u32) -> Result<()> {
    ensure!(
        prompt < context as usize,
        "prompt leaves no output space in context of {context} tokens"
    );
    let available = context - prompt as u32;
    let requested = r.max_tokens;
    r.max_tokens = requested.min(available);
    // Preserve the requested fraction if the context shortened the answer.
    // A budget beyond the actual limit has no cutoff.
    r.thinking_budget = r.thinking_budget.and_then(|budget| {
        let n = u64::from(r.max_tokens);
        let b = u64::from(budget);
        let cap = if requested == u32::MAX {
            b
        } else {
            b * n / u64::from(requested).min(b + n)
        };
        (cap < n).then_some(cap as u32)
    });
    Ok(())
}

impl Frontend {
    fn render(
        &self,
        r: &mut Request,
    ) -> Result<(Rendered, Embeddings, Option<bq_tokenizer::OpenTurn>)> {
        let media = Prepared::from_request(r, self.codec.family, self.info.vision, self.media)?;
        let (mut rendered, turn) = self.codec.render_turn(r)?;
        let embeddings = media.attach(&mut rendered, &self.codec)?;
        ensure!(!rendered.ids.is_empty(), "empty encoded prompt");
        ensure!(
            rendered
                .ids
                .iter()
                .chain(r.stop_token_ids.iter())
                .all(|&id| id < self.info.vocabulary && self.codec.piece(id).is_ok()),
            "token id outside tokenizer vocabulary"
        );
        let turn = if embeddings.spans.is_empty() {
            turn
        } else {
            None
        };
        Ok((rendered, embeddings, turn))
    }
    fn tokenize(&self, r: &Request) -> Result<Vec<u32>> {
        r.validate()?;
        Plan::for_request(r)?;
        Ok(self.render(&mut r.clone())?.0.ids)
    }
    // Reserve enough staging for a producer before rasterization. Actual
    // RGB length replaces this upper bound as soon as preparation succeeds.
    fn staging(&self, r: &Request) -> usize {
        match &r.input {
            Input::Text(s) => s.len(),
            Input::Tokens(ids) => ids.len().saturating_mul(4),
            Input::Chat(messages) => {
                let mut bytes = 0usize;
                let mut rgb = 0usize;
                for part in messages.iter().flat_map(|m| &m.parts) {
                    let n = match part {
                        Part::Text(s)
                        | Part::Reasoning(s)
                        | Part::ToolResult { content: s, .. } => s.len(),
                        Part::ToolCall(t) => t.arguments.to_string().len(),
                        Part::Media(m) => {
                            if m.kind == MediaKind::Image {
                                let patch = self.info.patch_size as usize;
                                rgb = rgb.saturating_add(
                                    3 * patch * patch * self.media.patches as usize,
                                );
                            } else {
                                rgb = self.media.rgb_bytes;
                            }
                            m.data.len()
                        }
                    };
                    bytes = bytes.saturating_add(n);
                }
                bytes.saturating_add(rgb.min(self.media.rgb_bytes))
            }
        }
    }
    fn job(&self, mut r: Request, context: u32) -> Result<(Pending, usize)> {
        r.validate()?;
        let plan = Plan::for_request(&r)?;
        let (rendered, embeddings, turn) = self.render(&mut r)?;
        resolve_output_limit(&mut r, rendered.ids.len(), context)?;
        let constraint = if r.constrained() {
            let mut lock = self
                .grammar
                .lock()
                .map_err(|_| anyhow::anyhow!("constraint factory unavailable"))?;
            if lock.is_none() {
                *lock = Some(Arc::new(Factory::new(
                    self.codec.clone(),
                    self.info.vocabulary,
                )?));
            }
            let factory = Arc::clone(lock.as_ref().unwrap());
            drop(lock);
            Some(if !matches!(r.input, Input::Chat(_)) {
                factory.start(plan.context("missing schema")?)?
            } else {
                factory.start_tools(&r, &self.codec, rendered.thinking)?
            })
        } else {
            None
        };
        let decoder = Decoder::new(&r, self.codec.family, rendered.thinking, constraint);
        let salt = Sha256::digest(r.cache_salt.as_bytes());
        let s = &r.sampling;
        let mut job = Job {
            prompt: rendered.ids,
            head: rendered.head.try_into()?,
            tail: rendered.tail.try_into()?,
            images: embeddings
                .spans
                .into_iter()
                .map(|im| Image {
                    offset: im.offset,
                    tokens: im.tokens,
                    h: im.h,
                    w: im.w,
                    lo: im.lo,
                    hi: im.hi,
                    content_h: im.content_h,
                    content_w: im.content_w,
                    frames: im.frames,
                    pool: im.pool,
                })
                .collect(),
            pixels: embeddings.pixels,
            max_tokens: r.max_tokens,
            priority: r.priority as u8,
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            min_p: s.min_p,
            presence: s.presence_penalty,
            frequency: s.frequency_penalty,
            repetition: s.repetition_penalty,
            seed: s.seed,
            salt_lo: u64::from_le_bytes(salt[..8].try_into()?),
            salt_hi: u64::from_le_bytes(salt[8..16].try_into()?),
            constrained: r.constrained(),
            progress: r.report_progress,
            ignore_eos: r.ignore_eos,
            ..Job::default()
        };
        let strict = r.strict_thinking && rendered.thinking && !r.constrained() && !r.ignore_eos;
        let can_think = rendered.thinking
            || (matches!(r.input, Input::Chat(_)) && !self.codec.family.is_qwen());
        if (can_think && r.thinking_budget.is_some()) || strict {
            ensure!(
                matches!(r.input, Input::Chat(_)),
                "thinking budget requires chat input"
            );
            let (start, end, alt) = match self.codec.family {
                Family::Inkling => (
                    "<|message_model|><|content_thinking|>",
                    "<|end_message|>",
                    "<|end_message|>",
                ),
                Family::Muse => (
                    "<|start|>assistant to=self<|message|>",
                    "<|eom|>",
                    "<|eom|>",
                ),
                Family::Nemo => ("[THINK]", "[/THINK]", "[TOOL_CALLS]"),
                _ => ("<think>", "</think>", "<tool_call>"),
            };
            job.strict_thinking = strict;
            job.budget = r
                .thinking_budget
                .unwrap_or(r.max_tokens)
                .max(u32::from(self.codec.family == Family::Nemo));
            job.thinking_end = self.codec.encode(end)?;
            if let Some(text) = &r.thinking_end_text {
                let mut ids = thinking_prefix(&self.codec, text)?;
                ids.extend(job.thinking_end);
                job.thinking_end = ids;
            }
            job.also_ends = if r.uses_tools()
                && (self.codec.family.is_qwen() || self.codec.family == Family::Nemo)
            {
                self.codec
                    .token_id(alt)
                    .unwrap_or(*job.thinking_end.last().unwrap())
            } else {
                *job.thinking_end.last().unwrap()
            };
            job.thinking_returns = matches!(self.codec.family, Family::Inkling | Family::Muse);
            job.thinking_header = self.codec.family == Family::Muse;
            if !rendered.thinking || job.thinking_returns {
                job.thinking_start = self.codec.encode(start)?;
            }
        }
        let bytes =
            job.pixels.len() + 4 * job.prompt.len() + std::mem::size_of_val(job.images.as_slice());
        Ok((Pending { job, decoder, turn }, bytes))
    }
}

/// Clones submit work to the same owner thread. The last handle shuts it down.
#[derive(Clone)]
pub struct Engine {
    scheduler: Scheduler<Pending>,
    frontend: Arc<Frontend>,
    context: u32,
}
impl Engine {
    pub fn open(config: Config) -> Result<Self> {
        Model::prepare(config)?.load()
    }
    pub async fn open_async(config: Config) -> Result<Self> {
        tokio::task::spawn_blocking(move || Self::open(config)).await?
    }
    pub fn family(&self) -> Family {
        self.frontend.codec.family
    }
    pub fn name(&self) -> &str {
        &self.frontend.info.name
    }
    pub fn context(&self) -> u32 {
        self.context
    }
    pub fn tokenize(&self, r: &Request) -> Result<Vec<u32>> {
        self.frontend.tokenize(r)
    }
    pub fn count(&self, r: &Request) -> Result<usize> {
        Ok(self.tokenize(r)?.len())
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.frontend.codec.decode(ids)
    }
    pub fn stream(&self, r: Request) -> Result<Stream> {
        let start = Instant::now();
        let timeout = r.timeout;
        self.scheduler
            .submit_with(start, timeout, self.frontend.staging(&r), || {
                self.frontend.job(r, self.context)
            })
    }
    pub async fn stream_async(&self, r: Request) -> Result<Stream> {
        let engine = self.clone();
        tokio::task::spawn_blocking(move || engine.stream(r)).await?
    }
    pub fn generate(&self, r: Request) -> Result<Response> {
        let mut result = Collector::default();
        for event in self.stream(r)? {
            if let Some(value) = result.push(&event?)? {
                return Ok(value);
            }
        }
        anyhow::bail!("no completion")
    }
    pub async fn generate_async(&self, r: Request) -> Result<Response> {
        let mut stream = self.stream_async(r).await?;
        let mut result = Collector::default();
        while let Some(event) = stream.recv().await {
            if let Some(value) = result.push(&event?)? {
                return Ok(value);
            }
        }
        anyhow::bail!("no completion")
    }
    pub fn status(&self) -> Result<Status> {
        self.scheduler.status()
    }
    pub fn clear_cache(&self) -> Result<()> {
        self.scheduler.clear_cache()
    }
    pub fn shutdown(&self) -> Result<()> {
        self.scheduler.shutdown()
    }
    pub async fn status_async(&self) -> Result<Status> {
        let scheduler = self.scheduler.clone();
        tokio::task::spawn_blocking(move || scheduler.status()).await?
    }
    pub async fn clear_cache_async(&self) -> Result<()> {
        let scheduler = self.scheduler.clone();
        tokio::task::spawn_blocking(move || scheduler.clear_cache()).await?
    }
    pub async fn shutdown_async(&self) -> Result<()> {
        let scheduler = self.scheduler.clone();
        tokio::task::spawn_blocking(move || scheduler.shutdown()).await?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_uses_remaining_context_and_respects_smaller_limits() {
        let mut r = Request::user("hello");
        resolve_output_limit(&mut r, 26, 4096).unwrap();
        assert_eq!(r.max_tokens, 4070);
        let mut explicit = r.with_max_tokens(2048);
        resolve_output_limit(&mut explicit, 26, 4096).unwrap();
        assert_eq!(explicit.max_tokens, 2048);
        explicit.thinking_budget = Some(512);
        resolve_output_limit(&mut explicit, 2304, 4096).unwrap();
        assert_eq!(
            (explicit.max_tokens, explicit.thinking_budget),
            (1792, Some(448))
        );
        assert!(resolve_output_limit(&mut explicit, 4096, 4096).is_err());
        assert!(resolve_output_limit(&mut explicit, 4097, 4096).is_err());
    }
}
