use anyhow::{ensure, Result};
use bq_formats::{DFlash2, Weights};
use bq_metal::text::{
    Activations, CacheReport, Inkling, InklingKernels, KvFormat, Prediction, Session, Verification,
    VerifyRows, MAX_CONTEXT,
};
use bq_tokenizer::Tokenizer;
use clap::{Args, ValueEnum};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, ValueEnum)]
enum Precision {
    Bf16,
    Fp32,
}

impl std::fmt::Display for Precision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Bf16 => "bf16",
            Self::Fp32 => "fp32",
        })
    }
}

#[derive(Args)]
pub struct Run {
    /// 本地 Qwen4 第一分片或 Inkling-2-Mini UD-IQ1_S GGUF
    #[arg(long)]
    model: PathBuf,
    /// 可重复传入，依次作为独立请求
    #[arg(long, required_unless_present = "ids_stdin")]
    prompt: Vec<String>,
    /// 基准管道：每行一组空格分隔的 token ID，只返回已确认的输出
    #[arg(long,conflicts_with_all=["prompt","raw","reasoning"])]
    ids_stdin: bool,
    /// 直接续写纯文本，不套用单轮对话模板
    #[arg(long)]
    raw: bool,
    #[arg(long,default_value="off",value_parser=["off","low","high","xhigh"])]
    reasoning: String,
    #[arg(long, default_value_t = 32)]
    max_tokens: usize,
    #[arg(long, default_value_t = 8192)]
    max_context: usize,
    /// Metal 预算（MiB），包含直接映射的专家、其他权重和 KV 扩容，不含主机缓存
    #[arg(long)]
    max_memory_mib: Option<usize>,
    /// 设为 0 使用贪心解码，正数按完整词表采样
    #[arg(long, default_value_t = 0.)]
    temperature: f32,
    /// 固定种子；随机数按目标 token 位置索引
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// 自动查找相邻 draft/，off 禁用；也可指定 BF16 草稿目录或文件
    #[arg(long, default_value = "auto")]
    draft: String,
    /// 依据置信度动态裁剪候选，或尽量验证全部 8 行
    #[arg(long,default_value="auto",value_parser=["auto","all"])]
    verify_rows: String,
    /// KV 缓存格式，循环状态始终保持 FP32
    #[arg(long, default_value = "bf16", value_enum)]
    kv_format: Precision,
    /// 投影输入的存储精度，默认 FP32
    #[arg(long, default_value = "fp32", value_enum)]
    activations: Precision,
    /// Inkling 内核。tiled 需 Apple9、Metal 4、BF16 激活与 KV，草稿投影转 AF4G64
    #[arg(long, default_value = "auto", value_parser = ["auto", "standard", "tiled"])]
    inkling_kernels: String,
    /// 内存中保存已处理提示词的状态上限，0 关闭
    #[arg(long, default_value_t = 0)]
    prefix_mib: usize,
    /// 显式指定持久化目录；默认不写磁盘
    #[arg(long)]
    ssd_dir: Option<PathBuf>,
    /// 每个缓存命名空间的 SSD 上限
    #[arg(long, default_value_t = 2048)]
    ssd_mib: usize,
    /// 区分同一模型下的用户或会话
    #[arg(long, default_value = "local")]
    cache_salt: String,
    /// 另存长提示词的中间检查点，每隔多少 token；0 只保存完整提示词
    #[arg(long, default_value_t = 0)]
    cache_step: usize,
    /// PLE 热行上限，每行 512 字节
    #[arg(long, default_value_t = 65536)]
    ple_rows: usize,
    /// 额外输出输入和生成的 Token ID、所选 token 的原始 logit
    #[arg(long)]
    trace: bool,
}

enum Engine<'a> {
    Qwen(Box<Session<'a>>),
    Inkling(Box<Inkling<'a>>),
}
impl Engine<'_> {
    fn begin(&mut self, prompt: &[u32]) -> Result<(Prediction, CacheReport)> {
        match self {
            Self::Qwen(s) => s.begin(prompt),
            Self::Inkling(s) => s.begin(prompt),
        }
    }
    fn advance(
        &mut self,
        anchor: u32,
        n: usize,
        mode: VerifyRows,
        stop: impl Fn(u32) -> bool,
    ) -> Result<Vec<Prediction>> {
        match self {
            Self::Qwen(s) => s.advance(anchor, n, mode, stop),
            Self::Inkling(s) => s.advance(anchor, n, mode, stop),
        }
    }
    fn verification(&self) -> Verification {
        match self {
            Self::Qwen(s) => s.verification(),
            Self::Inkling(s) => s.verification(),
        }
    }
    fn ple_stats(&self) -> (usize, usize) {
        match self {
            Self::Qwen(s) => s.ple_stats(),
            Self::Inkling(_) => (0, 0),
        }
    }
    fn metal_bytes(&self) -> (usize, usize) {
        match self {
            Self::Qwen(s) => s.metal_bytes(),
            Self::Inkling(s) => {
                let b = s.metal_bytes();
                (b, b)
            }
        }
    }
    fn metal_peak_bytes(&self) -> usize {
        match self {
            Self::Qwen(s) => s.metal_peak_bytes(),
            Self::Inkling(s) => s.metal_peak_bytes(),
        }
    }
    fn mapped_expert_bytes(&self) -> usize {
        match self {
            Self::Qwen(s) => s.mapped_expert_bytes(),
            Self::Inkling(s) => s.mapped_expert_bytes(),
        }
    }
}

pub fn run(args: Run) -> Result<()> {
    ensure!(
        (1..=MAX_CONTEXT).contains(&args.max_context)
            && (1..=args.max_context).contains(&args.max_tokens),
        "invalid generation budget"
    );
    ensure!(
        args.temperature.is_finite() && (0.0..=100.).contains(&args.temperature),
        "invalid temperature"
    );
    let mib = |n: usize| {
        n.checked_mul(1 << 20)
            .ok_or_else(|| anyhow::anyhow!("memory budget overflow"))
    };
    let limit = args.max_memory_mib.map(mib).transpose()?;
    ensure!(limit != Some(0), "max-memory-mib must be positive");
    let start = Instant::now();
    let model = Weights::open(&args.model)?;
    let tok = Tokenizer::load(model.header())?;
    let inkling = model.header().architecture.as_deref() == Some("inkling2_loop");
    ensure!(
        inkling || args.inkling_kernels == "auto",
        "--inkling-kernels only applies to Inkling-2-Mini"
    );
    let family = if inkling {
        "Inkling-2-Mini"
    } else {
        "Qwen4-35B-A3B"
    };
    ensure!(
        tok.vocab_size() == if inkling { 200058 } else { 248320 },
        "unsupported {family} vocabulary"
    );
    let prompts = args
        .prompt
        .iter()
        .map(|s| {
            let ids = if args.raw {
                tok.encode(s)
            } else {
                tok.chat(s, &args.reasoning)?
            };
            ensure!(
                !ids.is_empty() && ids.len() <= args.max_context - args.max_tokens,
                "empty prompt or prompt + max-tokens exceeds max-context"
            );
            Ok(ids)
        })
        .collect::<Result<Vec<_>>>()?;
    let path = match args.draft.as_str() {
        "auto" => DFlash2::discover(&args.model),
        "off" => None,
        s => Some(PathBuf::from(s)),
    };
    let file = path.as_deref().map(DFlash2::open).transpose()?;
    let mode = if args.verify_rows == "all" {
        VerifyRows::All
    } else {
        VerifyRows::Auto
    };
    let kv = match args.kv_format {
        Precision::Bf16 => KvFormat::Bf16,
        Precision::Fp32 => KvFormat::Fp32,
    };
    let activations = match args.activations {
        Precision::Bf16 => Activations::Bf16,
        Precision::Fp32 => Activations::Fp32,
    };
    let mut session = if inkling {
        let mut s = Inkling::load_with_kernels(
            &model,
            args.max_context,
            file.as_ref(),
            kv,
            limit,
            activations,
            match args.inkling_kernels.as_str() {
                "tiled" => InklingKernels::Tiled,
                "standard" => InklingKernels::Standard,
                _ => InklingKernels::Auto,
            },
        )?;
        s.set_sampling(args.temperature, args.seed)?;
        Engine::Inkling(Box::new(s))
    } else {
        let mut session = Session::load_with_activations(
            &model,
            args.max_context,
            args.ple_rows,
            file.as_ref(),
            kv,
            limit,
            activations,
        )?;
        session.set_sampling(args.temperature, args.seed)?;
        Engine::Qwen(Box::new(session))
    };
    if args.prefix_mib != 0 || args.ssd_dir.is_some() {
        let disk = mib(args.ssd_mib)?;
        let config = bq_cache::CacheConfig {
            memory_bytes: mib(args.prefix_mib)?,
            ssd: args.ssd_dir.map(|p| (p, disk)),
            salt: args.cache_salt,
        };
        match &mut session {
            Engine::Qwen(s) => s.configure_cache(config, args.cache_step)?,
            Engine::Inkling(s) => s.configure_cache(config, args.cache_step)?,
        }
    }
    let draft = if file.is_some() {
        "dflash2-bf16"
    } else {
        "off"
    };
    drop(file);
    let (used, planned) = session.metal_bytes();
    let metal_mib = used.div_ceil(1 << 20);
    let metal_plan_mib = planned.div_ceil(1 << 20);
    let mapped_expert_bytes = session.mapped_expert_bytes();
    let layout = match &session {
        Engine::Inkling(s) if s.uses_packed_tiles() => {
            if draft == "off" {
                " inkling_kernels=tiled draft_projection=off"
            } else {
                " inkling_kernels=tiled draft_projection=af4g64"
            }
        }
        Engine::Inkling(_) if draft == "off" => " inkling_kernels=standard draft_projection=off",
        Engine::Inkling(_) => " inkling_kernels=standard draft_projection=bf16",
        Engine::Qwen(_) => "",
    };
    let settings = format!(
        "family={family} max_context={} draft={draft} verify_rows={} kv={} state=fp32 activations={} mapped_expert_bytes={mapped_expert_bytes}{layout}",
        args.max_context, args.verify_rows, args.kv_format, args.activations
    );
    eprintln!(
        "{family}  load_s={:.3}  {settings} temperature={} seed={} \
         metal_mib={metal_mib} metal_plan_mib={metal_plan_mib}",
        start.elapsed().as_secs_f64(),
        args.temperature,
        args.seed
    );
    use std::io::{self, BufRead, Write};
    let mut prompts = prompts.into_iter();
    let mut stream = io::stdin().lock().lines();
    let mut out = io::stdout().lock();
    if args.ids_stdin {
        writeln!(
            out,
            "ready metal_mib={metal_mib} metal_plan_mib={metal_plan_mib} {settings} \
             metal_limit_bytes={} ple_bytes={}",
            limit.unwrap_or(0),
            if inkling { 0 } else { args.ple_rows * 512 }
        )?;
        out.flush()?;
    }
    loop {
        let prompt = if args.ids_stdin {
            let Some(line) = stream.next().transpose()? else {
                break;
            };
            let ids = line
                .split_ascii_whitespace()
                .map(str::parse::<u32>)
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(
                !ids.is_empty() && ids.len() <= args.max_context - args.max_tokens,
                "invalid prompt length for context"
            );
            ids
        } else {
            let Some(ids) = prompts.next() else {
                break;
            };
            ids
        };
        if args.trace {
            eprintln!("prompt={prompt:?}");
        }
        let (before_hits, before_misses) = session.ple_stats();
        let start = Instant::now();
        let (prediction, cache) = session.begin(&prompt)?;
        let mut batch = vec![prediction];
        let first = Instant::now();
        let mut generated = Vec::new();
        'generate: loop {
            for next in &batch {
                if args.trace {
                    eprintln!("id={} logit={:.5}", next.id, next.logit);
                }
                if tok.is_stop(next.id) {
                    break 'generate;
                }
                generated.push(next.id);
                if args.ids_stdin {
                    writeln!(out, "token {}", next.id)?;
                    out.flush()?;
                }
            }
            if generated.len() == args.max_tokens {
                break;
            }
            let anchor = generated[generated.len() - 1];
            batch = session.advance(anchor, args.max_tokens - generated.len(), mode, |id| {
                tok.is_stop(id)
            })?;
        }
        let elapsed = first.elapsed().as_secs_f64();
        let prefill = (first - start).as_secs_f64();
        let (hits, misses) = session.ple_stats();
        let stats = session.verification();
        let source = match cache.source {
            bq_cache::CacheSource::Memory => "memory",
            bq_cache::CacheSource::Ssd => "ssd",
            bq_cache::CacheSource::Miss => "miss",
        };
        let report = format!(
            "prompt_tokens={} output_tokens={} ttft_ms={:.3} prefill_tok_s={:.2} \
             decode_tok_s={:.2} total_ms={:.3} ple_hits={} ple_misses={} cycles={} \
             proposed={} accepted={} copied={} wide_copies={} delta_replays={} trees={} redirects={} acceptance={:.4} \
             cache={source} cached_tokens={} snapshots={} invalid_cache={} \
             shared_kv_bytes={} ssd_prefix_bytes={} lookup_ms={:.3} restore_ms={:.3} store_ms={:.3}",
            prompt.len(),
            generated.len(),
            prefill * 1e3,
            (prompt.len() - cache.reused) as f64 / prefill.max(1e-9),
            generated.len().saturating_sub(1) as f64 / elapsed.max(1e-9),
            (prefill + elapsed) * 1e3,
            hits - before_hits,
            misses - before_misses,
            stats.cycles,
            stats.proposed,
            stats.accepted,
            stats.copied,
            stats.wide_copies,
            stats.delta_replays,
            stats.trees,
            stats.redirects,
            stats.accepted as f64 / stats.proposed.max(1) as f64,
            cache.reused,
            cache.stored,
            cache.invalid,
            cache.shared_kv_bytes,
            cache.ssd_prefix_bytes,
            cache.lookup.as_secs_f64() * 1e3,
            cache.restore.as_secs_f64() * 1e3,
            cache.store.as_secs_f64() * 1e3,
        );
        let text = if args.ids_stdin || args.raw {
            tok.decode(&generated)?
        } else {
            let answer = tok.chat_reply(&generated)?;
            if inkling && answer.is_empty() && generated.len() == args.max_tokens {
                eprintln!("Inkling 已达到输出上限，尚未生成正文。可增大 --max-tokens。");
            }
            answer
        };
        if args.ids_stdin {
            writeln!(
                out,
                "done {report} metal_bytes={} metal_peak_bytes={} bytes={}",
                session.metal_bytes().0,
                session.metal_peak_bytes(),
                text.len()
            )?;
        } else {
            eprintln!("{report}");
        }
        writeln!(out, "{text}")?;
        out.flush()?;
    }
    Ok(())
}
