# BQEngine 1.0 开发版接入指南

开发版交付 Rust 推理库和本地 CLI。[Rust 迁移与同机对照](rust-port-v1.md)记录计算图移植范围、正确性检查和推理指标。宿主提供会话历史、身份隔离、媒体字节和工具实现，负责网络传输。BQEngine 不监听端口。

**验证范围**　已检查构建、接口、调度、模型元数据与媒体处理，并用本机 [Qwen4-35B-A3B XL](qwen4-v1.md) 和 [Inkling-2-Mini IQ1_S](inkling-v1.md) 分别搭配对应的 DFlash2 完成单请求和四路并发对照。文中模型能力表示已编译的实现范围。其他权重、视觉输出、速度和质量的验收进度见[任务清单](task.md)。

## 构建与离线检查

扩展计算图要求 Apple Silicon、Apple GPU 家族 9 或以上、macOS 26.4 或以上、Xcode 命令行工具和稳定版 Rust。当前开发机为 M4 Pro。本项目将 Metal 4 着色器源码嵌入库，系统 Metal 在创建设备后编译。首次冷启动包括编译与执行图预热。无需安装独立的 Metal 命令行编译器。

在仓库根目录执行下列命令。首次构建会获取 Cargo 依赖。依赖已缓存时可加 `--offline`。

```sh
cargo build --locked --release -p bq-engine -p bq-cli
BQ=target/release/bqengine
"$BQ" --version
"$BQ" models
printf '%s\n' '{"messages":[{"role":"user","content":"你好"}]}' | "$BQ" validate
printf '%s\n' '{"input":"hello","max_output_tokens":32}' | "$BQ" validate --protocol responses
printf '%s\n' '{"max_tokens":32,"messages":[{"role":"user","content":"你好"}]}' | "$BQ" validate --protocol messages
```

`validate` 不需要权重。它检查请求结构、参数冲突、内嵌媒体编码和约束语法。模板、词表、图像解码与上下文容量需要模型配置才能核对。`models` 直接读取内置计算图的层数、词表大小、原生和扩展上下文上限、KV 格式与适配器能力。

## 模型来源

| 路径 | 适用场景 |
|---|---|
| `bq_engine::local::LocalSession`、`bqengine run` | 现有 Qwen4 和 Inkling GGUF 单流路径。Rust 直接调度 Metal，支持关闭草稿、切换内核、固定 ID 基准及原来的缓存格式 |
| `bq_engine::Model`、`Engine`、`bqengine request` | 多请求、多模型格式、对话模板、工具、约束、视觉输入。每个实例加载一个目标和兼容的 DFlash2，多个调用方共享权重 |

主模型由调用方提供。GGUF 用单文件或 `-00001-of-0000N.gguf` 第一分片。Safetensors 使用含 `config.json`、词表和分片的快照目录，支持 MLX affine 4bit、其他内置量化、BF16 和支持的 FP8 格式。不同模型的量化、视觉和 KV 组合有各自约束。加载器依据架构字段、形状和量化布局识别，文件名不决定模型类型。

扩展路径优先使用显式 `--draft DIR`。省略后从相邻 `draft/`、BQEngine 缓存和本地 Hugging Face 快照中查找。Qwen4 也搜索旧 RadixArk 草稿。默认离线，缺少可用草稿时返回错误。仅在请求 `--download-draft` 或设置 `config.files.hub.download = true` 后才从对应的固定仓库取缺失草稿。可用 `--draft-revision` 限定完整的 40 位提交散列。下载先验证配置，再按同一提交取文件，限制总量，核对长度和权重 SHA-256 后原子发布。默认目录为 `~/.cache/bqengine/drafts`，可用 `BQENGINE_HOME` 改变根目录。运行和分词都不执行模型仓库中的脚本。

扩展路径在私有临时目录里组织元数据和只读文件链接。整个实例存续期间应保持原始文件不可变。模型或适配器替换后需新建实例。`describe` 的 `source` 区分 GGUF 和 Safetensors，`encoding` 报告配置声明的编码。混合量化仍以各张量为准。可用 `--tokenizer DIR` 覆盖自动发现的分词器。Qwen4 支持本地 `tokenizer-compat/`，也可读取带有额外标记映射的 `tiktoken.model`。对话使用本地 Jinja 模板，Mistral 5 Nano 使用内置模板。没有可用模板时仍可提交纯文本或原始 ID。

```sh
# 只检查本地配置、词表和张量布局
"$BQ" describe --model "$MODEL" --draft "$DRAFT"

# 只渲染和分词，不创建设备、不执行预热
"$BQ" request --model "$MODEL" --draft "$DRAFT" --tokenize-only --input chat.json
```

`Model::prepare` 建立元数据和分词接口。`Model::check_weights` 在 CPU 上核对张量计划。`Model::load` 会检查权重、创建 Metal 资源并执行用于调度的启动预热。`Engine::open` 一次完成两步。启动后可用 `engine.context()` 查询当前预算实际容纳的上下文。

### 已编译的模型配置

| 家族 | 最大上下文 token | 输入 | LoRA |
|---|---:|---|---|
| Qwen4-35B-A3B | 1,048,576 | 文本、图片、PDF | 支持 |
| Qwen3.8-27B、Qwen3.8-Flash-Next | 1,010,000 | 文本、图片、PDF | 支持 |
| Qwen3.6-35B-A3B、Qwen3.5-122B-A10B | 1,010,000 | 文本、图片、PDF | 支持 |
| Flint | 262,144 | 文本 | 支持 |
| Inkling-2-Mini | 1,010,000 | 文本、图片、PDF | 未开放 |
| Muse-Glimmer-1.5-30B | 1,048,576 | 文本、图片、PDF、视频 | 支持 |
| Mistral 5 Nano（NemoChonk-Nano-95B-A7B） | 1,048,576 | 文本、图片、PDF | 未开放 |

表中为模型上限，实际可用长度受设备内存、SSD、并发宽度和权重影响。部分 Qwen3 系列在显式配置超过 262,144 token 的上下文时使用静态 YaRN。若需 PEFT 适配器，提供 `--lora DIR`。Qwen4 的循环适配器使用 `--loop-adapter DIR`。加载前检查配置和不兼容的组合。

GGUF 图片输入需要匹配的 `--projector FILE` 或相邻 `mmproj.gguf`。Safetensors 根据张量名前缀识别视觉分片。`--language-only` 禁用视觉。支持 JPEG、PNG、WebP、GIF 首帧，PDF 逐页提取文字和渲染图片，Muse 使用 AVFoundation 读取自包含 MP4 或 MOV。每组两帧，默认按 2 fps 采样，最多 600 帧。媒体按模型网格和时间戳展开成视觉位置，像素摘要参与缓存匹配。单图输入上限 32 MiB，PDF 合计 64 MiB、64 页，单视频 64 MiB。单请求展开后 RGB 默认上限 384 MiB，受 `MediaLimits` 和队列预算进一步约束。

## Rust 接入

外部项目通过路径依赖集成，下面的相对路径按宿主目录调整。

```toml
[dependencies]
bq-engine = { path = "../bqengine/crates/bq-engine" }
bq-api = { path = "../bqengine/crates/bq-api" }
anyhow = "1"
serde_json = "1"
```

以下示例会执行推理。完整的同步流式调用见 [stream.rs](../crates/bq-engine/examples/stream.rs)。

```rust
use anyhow::Result;
use bq_engine::{Config, Engine, Message, Request, Response};

fn answer(model: &str, draft: &str) -> Result<Response> {
    let mut cfg = Config::new(model).with_draft(draft);
    cfg.context = 8192;
    cfg.lanes = 4;
    let engine = Engine::open(cfg)?;
    let mut req = Request::chat(vec![
        Message::system("用简短中文回答。"),
        Message::user("什么是前缀缓存？"),
    ]).with_max_tokens(128);
    req.cache_salt = "tenant-a".into();
    let response = engine.generate(req)?;
    engine.shutdown()?;
    Ok(response)
}
```

- `Request::prompt` 走普通文本补全。`Request::tokens` 接受原始 ID。`Request::chat` 支持多轮消息、工具历史和 `Part::Media`。对话可传 `reasoning_effort` 和 `thinking_budget`。采样参数包含温度、top-p、top-k、min-p、三种惩罚和种子，默认贪心。
- `Engine::clone` 共享同一模型线程。`stream` 返回可迭代的 `Stream`，异步宿主可在 Tokio 运行时调用 `open_async`、`stream_async`、`recv().await` 和 `generate_async`。同一实例可并发提交多个流。
- `Event::Delta` 里的 ID 均已确认。完整 UTF-8 字符和潜在停止词会延后输出。思考和正文分字段，停止符可能占用 ID 和计数。草稿中被拒绝的行不会进入结果。
- `stream.cancellation()` 返回可跨线程使用的取消句柄。可直接调用 `stream.cancel()`，或丢弃流终止请求。慢消费者填满有界通道时只取消该请求，调用方读取已排队的结果后获得错误。设置 `Request::timeout` 可限制请求耗时。
- 最后的 `Event::Done` 包含用量和耗时、草稿总数、接受数量及接受率。没有候选时接受率为空。使用 `status()` 查询模型、排队、活跃请求、批宽、GPU 缓冲区、缓存与 PLE/专家读取统计。`clear_cache()` 仅在空闲时清理当前实例的缓存并重新创建执行图，存在重载成本。`shutdown()` 取消未完成请求，等待在途工作并关闭缓存。三个操作也有异步版本。

## 协议与约束

`bq_api::Call::parse` 解析 `Protocol::Chat`、`Responses` 或 `Messages`，由宿主把 `call.request` 交给目标引擎。`call.response` 编码整条回复，`call.encoder(model).push(&event)` 将引擎事件转换成零到多个协议对象。每个请求要持有自己的编码器。HTTP、SSE 边界和结束标记由宿主添加。Responses 历史应作为 `input` 传入，宿主自行解析 `previous_response_id`。媒体通过内嵌 base64 传入，外部路径和 URL 需由宿主先读取。

```json
{
  "stream": true,
  "messages": [{"role":"user","content":"返回杭州的城市名"}],
  "max_completion_tokens": 64,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "city",
      "schema": {
        "type": "object",
        "properties": {"city":{"type":"string"}},
        "required": ["city"],
        "additionalProperties": false
      }
    }
  }
}
```

将上面的请求存为 `chat.json`。以下命令中第一行只校验 JSON，后两行会执行模型推理。

```sh
"$BQ" validate --protocol chat --input chat.json
"$BQ" request --model "$MODEL" --draft "$DRAFT" --protocol chat --input chat.json --stats
"$BQ" request --model "$MODEL" --draft "$DRAFT" --batch --lanes 4 --input batch.json
```

批次文件为同一协议的请求数组。每个输出行带有输入下标 `index` 和 `event`。流式请求每个协议对象占一行，非流式请求输出整条响应。`--stats` 在标准错误输出用量与引擎统计。

`json_schema` 使用 llguidance 为每条候选路径生成允许的 token 掩码，最终值再经 JSON Schema 校验。只接受本地 JSON 指针引用。工具使用同一约束机制。一次请求可自动选择正文或一个工具，也可禁止、强制或指定工具。需要多步时由宿主把 `ToolCall` 和 `ToolResult` 放回下一轮。只有完整、校验通过的调用才返回工具名和参数，宿主负责权限与执行。协议适配覆盖上述输入、流式、用量与工具字段，不提供厂商的会话存储、签名服务和托管工具。

- 工具与独立的 `json_schema` 二选一。设置 `tool_choice=none` 后可以保留历史工具定义。
- 约束从第一个生成 token 开始，模板会关闭自由思考。显式思考预算、额外停止串和 `ignore_eos` 不能与该模式同时使用。
- 输出达到长度上限时检查结束原因。未闭合 JSON 只能作为截断文本处理。工具被截断时没有可执行调用。

## 调度与缓存

`lanes` 最大为 64，默认 4。Rust 侧控制入队、输入预算、超时和回压。内置批处理器在共享权重上交替规划预填充与解码，按命令切分长提示，支持等待、挂起和恢复。可设置前台、普通或后台优先级。内存压力控制在 GPU 命令间隙回收空闲空间。

`--max-memory-mib` 设置设备安全预算以内的上限。PLE 和专家缓存用 `--ple-mib`、`--expert-mib` 配置，省略时自动选择。默认 KV 是 INT8，还可选 BF16，Qwen4 可用 NVFP4，Muse 可用分组 Q4。草稿验证行数可选 `auto` 或 `all`。

默认不写持久化的提示与回答缓存。正数 `--ssd-mib` 启用 SSD 层，指定 `--cache-dir` 后跨进程持久化。引擎使用该目录下的 `bq-v1/`，私有密钥为 `slots.key`。模型文件身份、量化、上下文和适配器影响缓存命名空间。共享实例的宿主应为每个租户设置独立的 `cache_salt`。缓存写入受配额、卷空间和可选的每日写入预算约束。本地卷预留容量的 5%，最多预留 10 GiB。用量统计中的 Metal 缓冲区字节不等于进程总内存。

扩展计算图的 Rust 实现使用 `.bqkv2` 加密缓存。已有的旧版槽文件保留在磁盘上，首次运行 Rust 版时需要重新计算前缀。直接 GGUF 单流路径的缓存格式保持不变。

`--verify-rows auto` 会测量不同批宽和行数的开销，并在 macOS 用户缓存目录的 `bqengine-timing` 下保存行数与耗时。启动时会复核这些值，遇到异常计时会补测。记录中不含请求文本、token 或模型权重。单路贪心解码在预计速度接近时优先用满 8 行。动态选行会影响数值计算顺序，同一个种子也可能产生不同结果。复核确认序列时可先使用 `--verify-rows all`。

## 复核无模型路径

按改动选用下列模块测试。调度和权重布局测试在 CPU 上运行。最后两项需要 Metal 4 设备，其中 `encode_model_kernels` 使用占位缓冲区编码各架构的计算命令，不提交推理。

```sh
cargo test --locked -p bq-engine --lib fixtures
cargo test --locked -p bq-models --lib runtime::scheduler
cargo test --locked -p bq-models --lib weights::source::tests
cargo test --locked -p bq-vision --lib -- pdfkit avfoundation
cargo test --locked -p bq-models --lib embedded_metal_compiles_without_weights
cargo test --locked --release -p bq-models --lib encode_model_kernels -- --ignored
```
