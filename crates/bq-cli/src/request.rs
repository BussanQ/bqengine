use anyhow::{anyhow, ensure, Context, Result};
use bq_api::{Call, Defaults, Protocol, StrictThinking};
use bq_engine::{Activations, Config, Engine, Family, Kv, Model, Residency, Verification};
use clap::Args;
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{self, Read, Write},
    path::PathBuf,
    sync::Mutex,
};

#[derive(Args)]
pub struct Source {
    /// 本地路径或 Hugging Face 仓库 owner/repo:量化版本，优先使用缓存
    #[arg(long)]
    model: PathBuf,
    /// 只使用本地模型和缓存，禁止联网下载主模型或草稿
    #[arg(long, conflicts_with = "download_draft")]
    offline: bool,
    /// 本地 DFlash2 目录，省略时查找相邻目录和缓存
    #[arg(long,conflicts_with_all=["download_draft","draft_revision"])]
    draft: Option<PathBuf>,
    /// 本地缺少匹配草稿时允许下载
    #[arg(long)]
    download_draft: bool,
    /// 固定草稿仓库的完整提交散列
    #[arg(long)]
    draft_revision: Option<String>,
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// GGUF 视觉投影文件
    #[arg(long, conflicts_with = "language_only")]
    projector: Option<PathBuf>,
    #[arg(long)]
    language_only: bool,
    /// PEFT 适配器目录
    #[arg(long)]
    lora: Option<PathBuf>,
    #[arg(long)]
    loop_adapter: Option<PathBuf>,
    /// 上下文长度，0 根据设备预算选择
    #[arg(long,default_value_t=0,value_parser=clap::value_parser!(u32).range(0..=1048576))]
    max_context: u32,
}
impl Source {
    fn config(self) -> Config {
        let mut c = Config::new(self.model);
        c.context = self.max_context;
        c.files.draft = self.draft;
        c.files.hub.offline = self.offline;
        c.files.hub.download = self.download_draft;
        c.files.hub.revision = self.draft_revision;
        c.files.projector = self.projector;
        c.files.tokenizer = self.tokenizer;
        c.files.language_only = self.language_only;
        c.files.lora = self.lora;
        c.files.loop_adapter = self.loop_adapter;
        c
    }
}

#[derive(Args)]
pub struct Input {
    #[arg(long,default_value="chat",value_parser=["chat","responses","messages"])]
    protocol: String,
    /// JSON 文件，省略时从标准输入读取
    #[arg(long)]
    input: Option<PathBuf>,
    /// 读取请求数组，输出每行带 index 字段
    #[arg(long)]
    batch: bool,
}
impl Input {
    fn read(&self) -> Result<Value> {
        const LIMIT: u64 = 128 << 20;
        let reader: Box<dyn Read> = match &self.input {
            Some(p) => Box::new(File::open(p)?),
            None => Box::new(io::stdin().lock()),
        };
        let mut bytes = Vec::new();
        reader.take(LIMIT + 1).read_to_end(&mut bytes)?;
        ensure!(bytes.len() as u64 <= LIMIT, "input exceeds 128 MiB");
        serde_json::from_slice(&bytes).context("expected a JSON request")
    }
    fn parse(&self, value: &Value, defaults: &Defaults) -> Result<Vec<Call>> {
        let protocol = self.protocol.parse::<Protocol>()?;
        if !self.batch {
            return Ok(vec![Call::parse_with(protocol, value, defaults)?]);
        }
        let items = value
            .as_array()
            .context("--batch expects an array of requests")?;
        ensure!(
            (1..=1024).contains(&items.len()),
            "expected 1 to 1024 requests"
        );
        items
            .iter()
            .enumerate()
            .map(|(i, v)| {
                Call::parse_with(protocol, v, defaults).with_context(|| format!("request {i}"))
            })
            .collect()
    }
}

fn sampling_option(value: &str) -> Result<String> {
    Defaults::default().set_sampling(value)?;
    Ok(value.into())
}
fn ending(value: &str) -> Result<String> {
    ensure!(
        value.ends_with("</think>"),
        "--thinking-end-text must end in </think>"
    );
    Ok(value.into())
}
fn strict_mode(value: &str) -> Result<StrictThinking> {
    Ok(match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" => StrictThinking::On,
        "0" | "false" | "off" => StrictThinking::Off,
        "auto" => StrictThinking::Auto,
        _ => anyhow::bail!("expected on, off, or auto"),
    })
}

#[derive(Args)]
pub struct Generation {
    /// 缺省采样参数，如 temperature=0，可重复设置
    #[arg(long, value_name="NAME=VALUE",value_parser=sampling_option)]
    sampling_default: Vec<String>,
    /// 强制所有请求使用指定思考等级
    #[arg(long,value_parser=bq_api::effort,conflicts_with="default_reasoning_effort")]
    reasoning_effort: Option<bq_engine::ReasoningEffort>,
    /// Chat 和 Responses 未指定时使用的思考等级
    #[arg(long,value_parser=bq_api::effort)]
    default_reasoning_effort: Option<bq_engine::ReasoningEffort>,
    /// 未指定思考预算时的上限
    #[arg(long)]
    thinking_token_budget: Option<u32>,
    /// 阻止在思考中采样到结束符，auto 仅针对提供工具的请求
    #[arg(long,default_value="off",num_args=0..=1,default_missing_value="on",value_parser=strict_mode,value_name="auto|on|off")]
    strict_thinking: StrictThinking,
    /// 思考预算用完时的结束文本，以 </think> 结尾
    #[arg(long,value_parser=ending)]
    thinking_end_text: Option<String>,
}
impl Generation {
    pub fn prepare(&self, config: Config) -> Result<(Model, Defaults)> {
        let model = Model::prepare(config)?;
        let defaults = self.defaults(model.family())?;
        if let Some(text) = &defaults.thinking_end_text {
            model.validate_thinking_end(text)?;
        }
        Ok((model, defaults))
    }

    pub fn defaults(&self, family: Family) -> Result<Defaults> {
        let mut d = Defaults::for_family(family);
        for option in &self.sampling_default {
            d.set_sampling(option)?;
        }
        d.effort = self.reasoning_effort;
        d.default_effort = self.default_reasoning_effort;
        d.strict = self.strict_thinking;
        d.thinking_budget = self.thinking_token_budget;
        d.thinking_end_text = self.thinking_end_text.clone();
        Ok(d)
    }
}

#[derive(Args)]
pub struct Run {
    #[command(flatten)]
    engine: EngineArgs,
    #[command(flatten)]
    generation: Generation,
    #[command(flatten)]
    input: Input,
    /// 只处理输入，打印 token ID 和数量，不创建设备或运行模型
    #[arg(long)]
    tokenize_only: bool,
    /// 在标准错误输出性能及缓存指标
    #[arg(long)]
    stats: bool,
}

#[derive(Args)]
pub struct EngineArgs {
    #[command(flatten)]
    source: Source,
    /// 用本地 Jinja 文件覆盖模型的对话模板
    #[arg(long)]
    chat_template_file: Option<PathBuf>,
    /// 同一模型最大并发宽度
    #[arg(long,default_value_t=4,value_parser=clap::value_parser!(u32).range(1..=64))]
    lanes: u32,
    #[arg(long, default_value_t = 0)]
    max_memory_mib: u64,
    #[arg(long,default_value="auto",value_parser=["auto","all"])]
    verify_rows: String,
    #[arg(long,default_value="int8",value_parser=["int8","bf16","nvfp4","q4"])]
    kv_format: String,
    #[arg(long,default_value="model",value_parser=["model","off","on","every-step"])]
    activations: String,
    #[arg(long)]
    bf16_state: bool,
    #[arg(long)]
    exact_cached_states: bool,
    /// 将支持的 16 位投影在加载时转换为 Q8_0
    #[arg(long)]
    quantize_f16: bool,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// SSD 缓存上限（MiB），默认自动确定，最多 32 GiB，0 禁用
    #[arg(long)]
    ssd_mib: Option<u64>,
    #[arg(long, default_value_t = 0)]
    ssd_writes_mib_per_day: u64,
    #[arg(long)]
    force_spill: bool,
    /// PLE 常驻缓存，0 表示完整加载，省略时按内存预算选择
    #[arg(long)]
    ple_mib: Option<u64>,
    /// 专家常驻缓存，0 表示完整加载，省略时按内存预算选择
    #[arg(long)]
    expert_mib: Option<u64>,
    #[arg(long)]
    expert_file_cache: bool,
    #[arg(long, default_value_t = 0)]
    sparse_kv_mib: u64,
    #[arg(long, default_value_t = 16384)]
    max_image_patches: u32,
    #[arg(long, default_value_t = 384)]
    max_rgb_mib: u64,
    #[arg(long,default_value_t=100,value_parser=clap::value_parser!(u32).range(50..=100))]
    gpu_share: u32,
}

fn mib(n: u64) -> Result<u64> {
    n.checked_mul(1 << 20).context("memory size overflow")
}
fn residency(size: Option<u64>) -> Result<Residency> {
    Ok(match size {
        None => Residency::Auto,
        Some(0) => Residency::Resident,
        Some(n) => Residency::Stream { bytes: mib(n)? },
    })
}
impl EngineArgs {
    pub fn config(self) -> Result<Config> {
        let mut config = self.source.config();
        config.lanes = self.lanes;
        config.chat_template_file = self.chat_template_file;
        config.memory_bytes = mib(self.max_memory_mib)?;
        if let Some(n) = self.ssd_mib {
            config.disk_bytes = mib(n)?;
        }
        config.disk_write_bytes_per_day = mib(self.ssd_writes_mib_per_day)?;
        config.cache_dir = self.cache_dir;
        config.ple = residency(self.ple_mib)?;
        config.experts = residency(self.expert_mib)?;
        config.sparse_kv_bytes = mib(self.sparse_kv_mib)?;
        config.expert_file_cache = self.expert_file_cache;
        config.force_spill = self.force_spill;
        config.gpu_share = self.gpu_share;
        config.media.patches = self.max_image_patches;
        config.media.rgb_bytes = mib(self.max_rgb_mib)?.try_into()?;
        config.queue.input_bytes = config
            .queue
            .input_bytes
            .max(config.media.rgb_bytes.saturating_add(16 << 20));
        config.kv = match self.kv_format.as_str() {
            "bf16" => Kv::Bf16,
            "nvfp4" => Kv::Nvfp4,
            "q4" => Kv::Q4,
            _ => Kv::Int8,
        };
        config.activations = match self.activations.as_str() {
            "off" => Activations::Off,
            "on" => Activations::On,
            "every-step" => Activations::EveryStep,
            _ => Activations::Model,
        };
        config.verify = if self.verify_rows == "all" {
            Verification::All
        } else {
            Verification::Auto
        };
        config.exact_cached_states = self.exact_cached_states;
        config.bf16_state = self.bf16_state;
        config.quantize_f16 = self.quantize_f16;
        Ok(config)
    }
}

fn write(value: Value) -> Result<()> {
    let mut out = io::stdout().lock();
    let data = serde_json::to_vec(&value)?;
    out.write_all(&data)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

pub fn models() -> Result<()> {
    let mut models = Vec::new();
    for c in bq_engine::capabilities()? {
        let f = Family::named(&c.name)?;
        models.push(json!({
            "family":c.name,"draft":f.draft(),"images":f.images(),"pdf":f.images(),"video":f.video(),
            "lora":c.lora,"loop_adapter":f==Family::Qwen4,
            "native_context":c.native_context,"maximum_context":c.maximum_context,
            "vocabulary":c.vocabulary,"layers":c.layers,"hidden_size":c.hidden,"kv_formats":c.kv_formats,
            "moe":c.experts,"recurrent":c.recurrent,"streamed_table":c.streamed_table,"sparse_kv":c.sparse_kv
        }));
    }
    write(models.into())
}
pub fn validate(input: Input) -> Result<()> {
    let calls = input.parse(&input.read()?, &Defaults::default())?;
    for (i, c) in calls.iter().enumerate() {
        bq_engine::validate_request(&c.request).with_context(|| format!("request {i}"))?;
    }
    write(json!({"valid":true,"protocol":input.protocol,"requests":calls.len()}))
}
pub fn describe(source: Source) -> Result<()> {
    let model = Model::prepare(source.config())?;
    model.check_weights()?;
    write(
        json!({"model":model.name(),"family":model.family().name(),"source":model.format(),"encoding":model.encoding(),
        "draft":model.draft(),"context":model.max_context(),"vocab_size":model.vocabulary(),
        "images":model.vision(),"pdf":model.vision(),"video":model.vision()&&model.family().video()}),
    )
}
fn process(engine: &Engine, call: Call, index: Option<usize>, stats: bool) -> Result<()> {
    let output = |value: Value| {
        write(if let Some(i) = index {
            json!({"index":i,"event":value})
        } else {
            value
        })
    };
    if call.stream {
        let mut encoder = call.encoder(engine.name());
        for result in engine.stream(call.request)? {
            let event = result?;
            if stats {
                if let bq_engine::Event::Done { usage, metrics, .. } = &event {
                    eprintln!("{}", json!({"index":index,"usage":usage,"metrics":metrics}));
                }
            }
            for v in encoder.push(&event)? {
                output(v)?;
            }
        }
        Ok(())
    } else {
        let reply = engine.generate(call.request.clone())?;
        if stats {
            eprintln!(
                "{}",
                json!({"index":index,"usage":reply.usage,"metrics":reply.metrics})
            );
        }
        output(call.response(&reply, engine.name()))
    }
}

pub fn run(args: Run) -> Result<()> {
    let config = args.engine.config()?;
    let lanes = config.lanes;
    let body = args.input.read()?;
    let (model, defaults) = args.generation.prepare(config)?;
    let calls = args.input.parse(&body, &defaults)?;
    drop(body);
    for (i, c) in calls.iter().enumerate() {
        bq_engine::validate_request(&c.request).with_context(|| format!("request {i}"))?;
    }
    if args.tokenize_only {
        for (index, c) in calls.iter().enumerate() {
            let ids = model.tokenize(&c.request)?;
            write(json!({"index":index,"input_tokens":ids.len(),"ids":ids}))?;
        }
        return Ok(());
    }
    let engine = model.load()?;
    let stats = args.stats;
    if args.input.batch {
        let threads = calls.len().min(lanes as usize);
        let input = Mutex::new(calls.into_iter().enumerate());
        let errors = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let Some((index, call)) = input.lock().unwrap().next() else {
                        break;
                    };
                    if let Err(e) = process(&engine, call, Some(index), stats) {
                        let _ = write(json!({"index":index,"error":format!("{e:#}")}));
                        errors.lock().unwrap().push(index);
                    }
                });
            }
        });
        let failures = errors.into_inner().unwrap();
        if !failures.is_empty() {
            return Err(anyhow!("{} batch requests failed", failures.len()));
        }
    } else {
        process(&engine, calls.into_iter().next().unwrap(), None, stats)?;
    }
    if stats {
        eprintln!("{}", serde_json::to_string(&engine.status()?)?);
    }
    engine.shutdown()
}
