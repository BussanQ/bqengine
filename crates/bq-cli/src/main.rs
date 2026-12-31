use std::io::{self, Write};
use std::path::PathBuf;

use anyhow::Result;
use bq_formats::Gguf;
use clap::{Args, Parser, Subcommand};

#[cfg(target_os = "macos")]
mod bench;
#[cfg(target_os = "macos")]
mod request;
#[cfg(target_os = "macos")]
mod run;
#[cfg(target_os = "macos")]
mod serve;

#[derive(Parser)]
#[command(
    name = "bqengine",
    version,
    about = "BQEngine 本地推理库、请求校验与 Metal 基准"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    #[cfg(target_os = "macos")]
    /// 列出内置模型家族与默认草稿
    Models,
    #[cfg(target_os = "macos")]
    /// 校验请求 JSON，不访问模型或网络
    Validate(request::Input),
    #[cfg(target_os = "macos")]
    /// 解析模型并检查权重、草稿和词表配置，不运行推理
    Describe(request::Source),
    #[cfg(target_os = "macos")]
    /// 在进程内处理协议 JSON，支持流式输出和并发批次
    Request(request::Run),
    #[cfg(target_os = "macos")]
    /// 启动 HTTP 服务，支持 Chat Completions、Responses、Messages 和 SSE 流式输出
    Serve(serve::Serve),
    /// 检测 Metal 设备，编译内核并校验一次矩阵向量乘法
    Doctor,
    /// 检查 GGUF 中可以用于基准测试的矩阵与专家栈
    Inspect {
        model: PathBuf,
        /// 只使用本地模型和缓存
        #[arg(long)]
        offline: bool,
    },
    /// 使用 GGUF 中的词表和合并规则
    Tokenize {
        /// 只使用本地模型和缓存
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        chat: bool,
    },
    #[cfg(target_os = "macos")]
    /// 使用 GGUF 在 Metal 上运行 Qwen4 或 Inkling-2-Mini 文本生成
    Run(run::Run),
    /// 对照 Rust 标量参考实现与 Metal GEMV
    Bench(BenchArgs),
}

#[derive(Args)]
struct BenchArgs {
    /// 只使用本地模型和缓存
    #[arg(long)]
    offline: bool,
    /// GGUF v3 文件或仓库（仓库默认第一分片，其他分片请指定本地路径）
    #[arg(long, requires = "tensor", required_unless_present = "synthetic")]
    model: Option<PathBuf>,
    /// inspect 列出的完整张量名
    #[arg(long, requires = "model")]
    tensor: Option<String>,
    /// 三维专家栈的专家编号，从 0 开始
    #[arg(long, requires = "model")]
    expert: Option<usize>,
    /// 不读取模型，改用固定的 4096 × 4096 合成矩阵
    #[arg(long, conflicts_with_all = ["model", "tensor", "expert"])]
    synthetic: bool,
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(3..))]
    warmup: u32,
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u32).range(10..))]
    runs: u32,
}

fn main() -> Result<()> {
    match execute() {
        // A consumer such as `head` may close a large tensor listing early.
        Err(err)
            if err
                .downcast_ref::<io::Error>()
                .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe) =>
        {
            Ok(())
        }
        other => other,
    }
}

fn gguf_path(model: PathBuf, offline: bool) -> Result<PathBuf> {
    let hub = bq_engine::Hub {
        offline,
        ..Default::default()
    };
    Ok(hub.resolve_gguf(&model, false)?.unwrap_or(model))
}

fn execute() -> Result<()> {
    match Cli::parse().command {
        #[cfg(target_os = "macos")]
        Command::Models => request::models(),
        #[cfg(target_os = "macos")]
        Command::Validate(input) => request::validate(input),
        #[cfg(target_os = "macos")]
        Command::Describe(input) => request::describe(input),
        #[cfg(target_os = "macos")]
        Command::Request(args) => request::run(args),
        #[cfg(target_os = "macos")]
        Command::Serve(args) => serve::run(args),
        Command::Inspect { model, offline } => {
            let model = gguf_path(model, offline)?;
            let file = Gguf::open(&model)?;
            let mut out = io::stdout().lock();
            writeln!(
                out,
                "GGUF v3  architecture={}  tensors={}",
                file.architecture.as_deref().unwrap_or("unknown"),
                file.tensors().len()
            )?;
            writeln!(out, "type\t[cols, rows, experts?]\tname")?;
            for t in file.tensors() {
                if let Ok(kind) = bq_tensor::Kind::try_from(t.ggml_type) {
                    if matches!(t.dimensions.len(), 2 | 3) {
                        writeln!(out, "{}\t{:?}\t{}", kind.label(), t.dimensions, t.name)?;
                    }
                }
            }
            Ok(())
        }
        Command::Tokenize {
            model,
            offline,
            prompt,
            chat,
        } => {
            let model = gguf_path(model, offline)?;
            let tokenizer = bq_tokenizer::Tokenizer::load(&Gguf::open(&model)?)?;
            let ids = if chat {
                tokenizer.chat(&prompt, "off")?
            } else {
                tokenizer.encode(&prompt)
            };
            let mut out = io::stdout().lock();
            writeln!(out, "{ids:?}")?;
            writeln!(out, "{}", tokenizer.decode(&ids)?)?;
            Ok(())
        }
        #[cfg(target_os = "macos")]
        Command::Run(args) => run::run(args),
        #[cfg(target_os = "macos")]
        Command::Doctor => bench::doctor(),
        #[cfg(target_os = "macos")]
        Command::Bench(mut args) => {
            if let Some(model) = args.model.take() {
                args.model = Some(gguf_path(model, args.offline)?);
            }
            bench::run(args)
        }
        #[cfg(not(target_os = "macos"))]
        _ => anyhow::bail!("doctor and bench require macOS with a Metal device"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn benchmark_pipe_is_an_exclusive_prompt_source() {
        let parse = |args: &str| Cli::try_parse_from(args.split_whitespace());
        assert!(parse("bqengine run --model m --ids-stdin").is_ok());
        assert!(
            parse("bqengine run --model m --ids-stdin --kv-format fp32 --activations bf16").is_ok()
        );
        assert!(parse("bqengine run --model m --ids-stdin --activations fp16").is_err());
        assert!(parse("bqengine run --model m --prompt hello --temperature 0.7 --seed 1").is_ok());
        assert!(parse("bqengine run --model m --ids-stdin --prompt hello").is_err());
        assert!(parse("bqengine run --model m --ids-stdin --raw").is_err());
        assert!(parse("bqengine run --model m").is_err());
    }

    #[test]
    fn requires_one_source_and_enforces_minimum_sample_counts() {
        let parse = |args: &str| Cli::try_parse_from(args.split_whitespace());
        assert!(parse("bqengine bench --model test.gguf --tensor w --expert 1").is_ok());
        assert!(parse("bqengine bench --synthetic").is_ok());
        assert!(parse("bqengine bench").is_err());
        assert!(parse("bqengine bench --model test.gguf").is_err());
        assert!(parse("bqengine bench --synthetic --tensor w").is_err());
        assert!(parse("bqengine bench --synthetic --warmup 2").is_err());
        assert!(parse("bqengine bench --synthetic --runs 9").is_err());
    }
}
