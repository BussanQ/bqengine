# BQEngine 1.0.1 接入指南

BQEngine 提供 Rust 推理库和本地 CLI。[Rust 迁移与同机对照](rust-port-v1.md)记录计算图移植范围、正确性检查和推理指标。Rust 库在进程内运行。CLI 的 `serve` 子命令提供 HTTP 和 SSE。调用方提供会话历史、身份隔离、媒体字节和工具实现。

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
| `bq_engine::Model`、`Engine`、`bqengine request`、`bqengine serve` | 多请求、多模型格式、对话模板、工具、约束、视觉输入。每个实例加载一个目标和兼容的 DFlash2，多个调用方共享权重 |

### 从 Hugging Face 缓存或下载 GGUF

`--model` 可以传入 `owner/repo:量化版本`。例如下面两条命令都优先查找本机缓存。第一条只检查已缓存的模型，第二条在缺少所需权重时自动联网。

```sh
"$BQ" describe --offline --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL
"$BQ" serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --model-name qwen4
```

- 先检查 BQEngine 的 `~/.cache/bqengine/models`，再检查 Hugging Face 缓存。可通过 `BQENGINE_HOME` 更改 BQEngine 缓存根目录。Hugging Face 路径依次读取 `HF_HUB_CACHE`、`HUGGINGFACE_HUB_CACHE`、`HF_HOME/hub` 和默认的 `~/.cache/huggingface/hub`。
- 优先查找本地 `refs/main` 指向的快照，再查其他快照。只使用同一快照内与量化版本匹配的完整文件组。命中后不检查远程更新。每个文件组可位于仓库根目录或与量化版本同名的子目录。
- 缺失时获取公开仓库的文件清单，按同一提交下载所选版本。默认识别配套的 `mmproj`，`--language-only` 可跳过视觉文件。下载按分片核对大小、SHA-256 和 GGUF 头部，再原子写入 BQEngine 缓存。重试时可复用已验证的完整分片。Hugging Face 缓存只读。
- `serve`、`request`、`describe` 优先使用显式 `--draft DIR`，否则查找相邻 `draft/`、BQEngine 草稿缓存、Hugging Face 快照和 macOS 上 Splash 已解析的兼容草稿。Qwen4 也查找旧 RadixArk 草稿。仓库模式下缺少必要草稿时自动从模型家族对应的仓库下载至 `~/.cache/bqengine/drafts`。
- `--offline` 或 `HF_HUB_OFFLINE=1` 禁止下载主模型和草稿。Rust 调用方可使用 `Config::new("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL")`，设置 `config.files.hub.offline = true` 可强制离线。

### 本地路径

GGUF 用单文件或 `-00001-of-0000N.gguf` 第一分片。Safetensors 使用含 `config.json`、词表和分片的快照目录，支持 MLX affine 4bit、其他内置量化、BF16 和支持的 FP8 格式。不同模型的量化、视觉和 KV 组合有各自约束。加载器依据架构字段、形状和量化布局识别。

使用本地主模型路径时，缺少草稿默认报错。可显式传入 `--download-draft` 或设置 `config.files.hub.download = true` 允许下载。用 `--draft-revision` 可指定完整的 40 位提交散列。下载先验证配置，再按同一提交取文件，核对长度和权重 SHA-256。运行和分词均不执行仓库中的脚本。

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

## HTTP 服务

```sh
target/release/bqengine serve --model "$MODEL" --draft "$DRAFT" \
  --model-name local --host 127.0.0.1 --port 8080 --lanes 4
```

启动时加载一次模型，所有接口共享调度器、权重与缓存。`serve` 与 `request` 共用模型、内存、缓存和并发参数。`--port 0` 让系统选择端口，启动日志会打印实际地址。按 Ctrl+C 或发送 SIGTERM 时停止接收新连接，等待最多 10 秒后取消剩余请求。

默认只监听本机，无需密钥。设置环境变量 `BQENGINE_API_KEY` 或指定 `--api-key` 后，所有接口都要求 `Authorization: Bearer <密钥>` 或 `x-api-key: <密钥>`。服务使用明文 HTTP，跨机器访问时建议通过提供 TLS 和访问控制的反向代理，并关闭 SSE 响应缓冲。

在另一个终端中运行以下示例。如果已启用认证，给每条 curl 命令加上 `-H "Authorization: Bearer $BQENGINE_API_KEY"`，并确保该终端也设置了密钥。

```sh
BASE=http://127.0.0.1:8080
curl "$BASE/health"
curl "$BASE/v1/models"

curl -N "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"你好"}],"stream":true,"stream_options":{"include_usage":true}}'

curl -N "$BASE/v1/responses" -H 'Content-Type: application/json' \
  -d '{"model":"local","input":"你好","max_output_tokens":256,"stream":true}'

curl -N "$BASE/v1/messages" -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"你好"}],"max_tokens":256,"stream":true}'
```

- `GET /health` 返回引擎状态、模型名、请求计数、实际上下文、并发宽度和缓存统计。`cache_disk_limit` 和 `cache_disk_bytes` 分别为 SSD 配额和已使用的字节数。`GET /v1/models` 列出当前模型及其有效的 `context_length` 和 `max_model_len`。默认 ID 为引擎模型名，可通过 `--model-name` 设置。请求中省略 `model` 会使用当前模型，传入其他 ID 返回 404。
- 三个 POST 接口都接受 JSON，正文上限为 128 MiB。`stream` 默认关闭，开启后响应类型为 `text/event-stream`。断开连接会取消尚未完成的生成。
- Chat Completions 以 `data: [DONE]` 结束，设置 `stream_options.include_usage` 可在结束前收到用量块。Responses 和 Messages 使用具名 SSE 事件，事件名与 JSON 的 `type` 一致。Responses 正常结束时发送 `response.completed`，输出达到上限时发送 `response.incomplete`。Messages 必填 `max_tokens`，以 `message_stop` 结束。
- `serve` 和 `request` 对 Chat Completions 和 Responses 默认使用全部剩余上下文作为输出上限。引擎在模板渲染、分词和媒体展开后扣除提示长度。显式指定 `max_completion_tokens`（Chat 也接受 `max_tokens`）、`max_output_tokens`（Responses）或 `max_tokens`（Messages）时取请求值与剩余空间的较小值。提示已占满上下文或请求值非正时，HTTP 接口返回 400。
- 思考和正文共用输出预算。若 Chat 返回 `finish_reason: "length"` 且 `content` 为空，请检查 `usage.completion_tokens_details.reasoning_tokens`。可提高输出上限，或在 Qwen4 请求中传入 `"enable_thinking": false` 直接生成正文。流式与非流式请求使用相同的预算。
- 服务不存储会话，需随请求提供历史。工具由调用方执行，媒体需内嵌。其他支持范围见[协议与约束](#协议与约束)。

### 采样与思考

`serve` 和 `request` 使用实际加载的模型家族选择默认值。请求中给出的字段优先，其次是可重复的 `--sampling-default NAME=VALUE`，例如 `--sampling-default temperature=0`。省略 `seed` 或传 `-1` 时每个请求独立生成 64 位种子，`0` 是有效的固定种子。非零温度下限为 0.01，温度 0 表示贪心，`top_k` 为 0 或 -1 时关闭该过滤。

| 模型 | temperature | top_p | top_k | min_p |
|---|---:|---:|---:|---:|
| Inkling-2-Mini | 1 | 1 | 0 | 0 |
| Qwen4、其他 Qwen 和 Flint | 1 | 0.95 | 20 | 0 |
| Qwen3.5-122B-A10B | 0.6 | 0.95 | 20 | 0 |
| Muse | 1 | 0.95 | 64 | 0 |
| NemoChonk | 1 | 1 | 0 | 0.005 |

- `--default-reasoning-effort` 在 Chat 和 Responses 省略思考等级时生效。`--reasoning-effort` 覆盖三种协议的请求值。两者互斥。Messages 默认关闭思考，`thinking.type` 为 `enabled` 时要求 `budget_tokens` 至少 1024，`adaptive` 默认用 high。`display` 为 `omitted` 或 `updates` 时隐藏思考文本，保留用量。
- `--thinking-token-budget N` 设置默认思考上限。请求内 `thinking_token_budget` 可覆盖它，-1 取消上限。Inkling 会自行开启思考，`enable_thinking: false` 传给模板的思考等级为 0，如需阻止它开始思考可设 `thinking_token_budget: 0`。达到上限时可用 `--thinking-end-text` 指定最多 64 个 token 的结束文本，末尾的 `</think>` 代表本模型的结束标记。
- `--strict-thinking` 默认 off，单独传入等于 on。它在模板已打开思考段的请求中屏蔽提前结束整轮的停止 token。auto 仅对提供可调用工具的请求生效。语法受限时由语法控制结束位置。输出上限仍然有效。
- `--chat-template-file PATH` 可覆盖对话模板。分词器若提供命名模板，声明工具时使用 `tool_use`，其他请求使用 `default`。自定义文件覆盖这两种模板。请求可以通过 `chat_template_kwargs` 传入模板选项。是否保留历史思考由模型模板根据 `preserve_thinking` 决定，框架在渲染前保留历史消息。Messages 支持 `context_management.edits` 的 `clear_thinking_20251015` 与 `keep: "all"`。

可在空闲的本机服务上运行 `python3 benchmarks/check_serve.py --port 8080`，验证三种协议的 JSON 和 SSE、并发请求、错误响应与断流取消。在有足够空间同时容纳各路短提示的配置上，加 `--check-lanes` 可验证省略输出上限时各路均能同时进入推理。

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

- `Request::prompt` 走普通文本补全。`Request::tokens` 接受原始 ID。`Request::chat` 支持多轮消息、工具历史和 `Part::Media`。对话可传 `reasoning_effort` 和 `thinking_budget`。采样参数包含温度、top-p、top-k、min-p、三种惩罚和种子。直接构造 Rust `Request` 时仍默认贪心，需使用模型采样参数时可选 `Sampling::for_family(family)` 并设置种子。
- `Engine::clone` 共享同一模型线程。`stream` 返回可迭代的 `Stream`，异步宿主可在 Tokio 运行时调用 `open_async`、`stream_async`、`recv().await` 和 `generate_async`。同一实例可并发提交多个流。
- `Event::Delta` 里的 ID 均已确认。完整 UTF-8 字符和潜在停止词会延后输出。思考和正文分字段，停止符可能占用 ID 和计数。草稿中被拒绝的行不会进入结果。
- `stream.cancellation()` 返回可跨线程使用的取消句柄。可直接调用 `stream.cancel()`，或丢弃流终止请求。慢消费者填满有界通道时只取消该请求，调用方读取已排队的结果后获得错误。设置 `Request::timeout` 可限制请求耗时。
- 最后的 `Event::Done` 包含用量和耗时、草稿总数、接受数量及接受率。没有候选时接受率为空。使用 `status()` 查询模型、排队、活跃请求、批宽、GPU 缓冲区、缓存与 PLE/专家读取统计。`clear_cache()` 仅在空闲时清理当前实例的缓存并重新创建执行图，存在重载成本。`shutdown()` 取消未完成请求，等待在途工作并关闭缓存。三个操作也有异步版本。

## 协议与约束

`bq_api::Call::parse` 解析 `Protocol::Chat`、`Responses` 或 `Messages`，由宿主把 `call.request` 交给目标引擎。要与服务使用相同的模型默认值，可用 `Call::parse_with(protocol, body, &Defaults::for_family(engine.family()))`。`call.response` 编码整条回复，`call.encoder(model).push(&event)` 将引擎事件转换成零到多个协议对象。每个请求要持有自己的编码器。HTTP、SSE 边界和结束标记由宿主添加。Responses 历史应作为 `input` 传入，宿主自行解析 `previous_response_id`。媒体通过内嵌 base64 传入，外部路径和 URL 需由宿主先读取。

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

### 工具调用

`tools` 声明客户端可执行的工具。省略 `tool_choice` 时默认为 `auto`。普通自动模式使用模型自带模板，模型可直接回答、先思考再回答或生成工具调用。引擎不额外插入工具选择提示词。正文、思考和工具参数均可增量输出。Chat 使用 `delta.tool_calls[index].function.arguments`，Responses 使用 `response.function_call_arguments.delta`，Messages 使用 `input_json_delta.partial_json`。按调用下标拼接片段。引擎在完整校验后发出参数对象的最后一个 `}`。Rust 的 `Event::ToolStart` 与 `Event::ToolArguments` 可用于预览，`Collector` 只收集已验证的 `Event::ToolCall`。调用被截断、取消或校验失败时，不应执行预览片段。

| 请求设置 | 行为 |
|---|---|
| `tool_choice: "auto"` | 默认允许同一轮返回多个调用，非严格模式不强制工具语法 |
| `tool_choice: "none"` | 保留工具定义，禁止生成调用 |
| `tool_choice: "required"` | 至少调用一个工具，Messages 使用 `{"type":"any"}` |
| 指定工具名称 | 仅允许指定的工具调用一次，其余工具定义保留在模板中 |
| `parallel_tool_calls: false` | 一轮最多一次调用，Messages 使用 `tool_choice.disable_parallel_tool_use: true` |
| `strict: true` | 对该工具施加参数约束并校验完整 JSON Schema。Chat 放在 `function` 中，Responses 和 Messages 放在工具对象上 |

Chat 可以在顶层和 `system`、`developer` 消息中声明工具。同一列表内拒绝重名，跨消息重复声明时采用最新定义。Inkling 原生模板可在对话中间声明，Qwen4 统一放在提示头部。渲染保留客户端的字段和顺序。普通消息和工具数据中的控制标记按字面文本编码，模板本身写入的标记仍按控制 token 编码。

`parallel_tool_calls: false` 限制调用次数，`auto` 下允许先输出说明再调用一次。工具名优先精确匹配，大小写不同仅在能唯一匹配时恢复。Inkling 的空调用头可以从 JSON 对象取名。未声明、歧义或调用头与对象名称冲突的工具会被拒绝。Qwen 标签中的同名参数保留首值，按参数声明处理整数、布尔值、枚举、联合类型和本地引用。

例如，下面的 Chat 请求把天气工具提供给模型。是否使用取决于模型的输出。

```json
{
  "messages": [{"role":"user","content":"东京现在的天气怎么样？"}],
  "tools": [{"type":"function","function":{
    "name":"get_weather","description":"查询城市的实时天气",
    "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
  }}],
  "tool_choice":"auto",
  "stream":true
}
```

引擎按模型格式识别调用，包括 Inkling 的 JSON 消息和 Qwen 的 XML 标签。非严格模式检查工具名称和参数对象格式，调用方还需检查参数、权限并执行工具。将助手的调用和带对应调用 ID 的结果放回下一轮。Rust 中构造 `Tool` 时需填写 `strict` 字段，普通自动调用设为 `false`。

### 结构化输出和显式约束

`json_schema` 使用 llguidance 为每条候选路径生成允许的 token 掩码，最终值再经 JSON Schema 校验。仅支持本地 JSON 指针引用。自动工具选择可同时指定正文格式，强制或指定工具时不能同时强制正文格式。引擎不追加 JSON 系统指令，也不改写模型的思考开关或手动补全提示末尾。客户端给出的格式可以传给原生模板，解码时按模型原生格式约束思考段和最终 JSON。思考仍占用输出预算，需要时可设置 `thinking_token_budget`。显式思考预算可与工具语法共用，达到预算后等待语法允许的结束位置。启用语法掩码时不能设置额外停止串或 `ignore_eos`。每个分词器的已编译语法采用 LRU 缓存，最多 32 项，缓存键的源码合计最多 8 MiB。相同语法的并发请求共享一次编译，不同语法可并行编译。每个请求使用独立的匹配器副本。遇到长度上限应检查结束原因，未闭合 JSON 只能作为截断文本处理。

## 调度与缓存

本节针对 `bqengine serve`、`bqengine request` 和 Rust `Engine`。省略 `--max-context` 或指定 `0` 时按模型原生窗口、Metal 预算和可用的稀疏 KV 存储确定上下文。显式指定的上下文若无法容纳，启动时会报错。Rust 请求的 `max_tokens` 默认值为 `u32::MAX`，提交时缩小到剩余空间。单流基准命令 `run` 保留原配置。

`lanes` 最大为 64，默认 4。Rust 侧控制入队、输入预算、超时和回压。内置批处理器在共享权重上交替规划预填充与解码，按命令切分长提示，支持等待、挂起和恢复。可设置前台、普通或后台优先级。调度器选择最高可运行优先级。同一请求被更高优先级工作压制的时间累计达到 10 秒后临时提升一级，获得一次有效调度后回到原优先级。`--gpu-share` 低于 100 时将短暂停累计到 50 毫秒再休眠。内存申请失败后间隔 100 毫秒重试，无资源进展超过 30 秒按超时处理。仅因通道已满而等待的时间不计入资源超时。空闲释放权重时同时释放设备端 KV 和工作区。

调度器按提示和已生成部分估算 KV 空间，并滚动预留接下来最多 4096 个输出 token。实际存储按 32 个 token 一页增长。支持稀疏 KV 的设备配置会优先让短请求驻留内存，容量不足时优先转移可释放空间较多的历史页。前台请求缺少通道或多路解码都无法扩展时，调度器可在 GPU 命令之间暂停低优先级请求，同优先级先暂停后加入者。恢复时从可用前缀重建 KV，保留已选 token、采样惩罚和语法状态，已发出的 token 不会重复发送。`/health` 的 `suspensions`、`resumptions` 和 `replayed_tokens` 记录暂停次数、恢复次数和重放量。

`--max-memory-mib` 设置设备安全预算以内的上限。PLE 和专家缓存用 `--ple-mib`、`--expert-mib` 配置，省略时自动选择。Qwen4 的自动 PLE 最多缓存 128K 个 token 对应的行数，内存较少时缩小。自动配置下，专家缓存为前 64K 上下文优先留出空间，同时保证最小专家工作区。默认 KV 是 INT8，还可选 BF16，Qwen4 可用 NVFP4，Muse 可用分组 Q4。草稿验证行数可选 `auto` 或 `all`。

CPU 侧缓存完整消息边界之前的分词结果，起始门槛为 4096 字节。每个分词器最多保留 `4 × lanes` 条前缀，另有最多 32 MiB 的 Qwen 和 Inkling 历史生成 token 缓存。按会话前缀和 `cache_salt` 隔离。已确认的助手消息按工具调用切分，Inkling 原生调用允许 JSON 键顺序和空格变化。该缓存只在进程内复用，取消、截断和有媒体输入的请求不写入历史生成缓存。`/health` 与 `--stats` 的 `tokenizer_prefix_tokens` 和 `reused_turn_tokens` 分别记录两类复用量，独立于设备端的 `cached_tokens`。

默认使用临时 SSD 缓存，正常关闭后清理。长度达到 2048 个 token 的临时前缀进入待写队列。引擎会合并相邻检查点并等待至少 10 秒，等请求不再使用且内存紧张时按需写入。持久模式保留系统前缀，其他检查点按已保存的共享前缀计算增量，新增达到 2048 个 token 后写盘，正常关闭时再保存仍在内存里的短扩展。内存申请等待期间暂停发起新的可选写入。增量记录保存新的 KV 页、模型状态和父记录引用。回收时先淘汰不再有依赖的记录。缺少父记录时放弃相应缓存，重新计算。活跃请求必须转移的稀疏 KV 历史页独立处理。自动配额为本地卷可用空间减去安全预留后的四分之一，最大 32 GiB。预留量为卷容量的 5%，最多 10 GiB。配额按需使用，无法确认本地卷可用空间时关闭自动磁盘缓存。长提示默认每 8192 个 token 设置中间检查点，同时保留系统前缀和提示末尾的可复用位置。

`--ssd-mib 0` 关闭 SSD，正数指定固定上限。Rust 配置使用 `AUTO_DISK_BYTES`、0 或指定的字节数。`--ssd-writes-mib-per-day` 默认为 0，不限制每日写入量。指定 `--cache-dir` 后跨进程持久化。引擎使用该目录下的 `bq-v1/`，私有密钥为 `slots.key`。模型文件身份、量化、上下文和适配器影响缓存命名空间。共享实例的宿主应为每个租户设置独立的 `cache_salt`。缓存写入受配额、卷空间和可选的每日写入预算约束。用量统计中的 Metal 缓冲区字节不等于进程总内存。

扩展计算图的 Rust 实现使用 `.bqkv2` 加密缓存。已有的旧版槽文件保留在磁盘上，首次运行 Rust 版时需要重新计算前缀。直接 GGUF 单流路径的缓存格式保持不变。

`--verify-rows auto` 会测量不同批宽和行数的开销，并在 macOS 用户缓存目录的 `bqengine-timing` 下保存行数与耗时。启动时会复核这些值，遇到异常计时会补测。记录中不含请求文本、token 或模型权重。常驻模型按预计接受 token 数与验证耗时之比选择行数，计入历史读取成本。有提示在等待时，选择额外验证行会考虑 500 ms 的单轮耗时目标。动态选行会影响数值计算顺序，同一个种子也可能产生不同结果。复核确认序列时可先使用 `--verify-rows all`。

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
