# BQEngine

BQEngine 是面向 Apple Silicon 的本地推理库和 CLI。单流和批处理两条路径均由 Rust 加载权重、管理缓存和调度 Metal。GPU 继续运行内置的 Metal 着色器。构建和运行都不需要外部 Splash、MLX 或 Python。

**当前为 `1.0.0-dev`。** V1.0 开发版已接入并发 API、九个模型变体、GGUF 和 Safetensors、草稿匹配、结构化输出、工具参数和多模态输入。[Rust 迁移对照](docs/rust-port-v1.md)比较同一台 Mac 上迁移前后的推理速度和确认 token。此前的 [Qwen4 XL](docs/qwen4-v1.md) 和 [Inkling-2-Mini IQ1_S](docs/inkling-v1.md) 报告保留了与 Splash 1.9.3 的单请求及四路并发对照，Qwen4 另含 llama.cpp v1.2.0 数据。正式版待逐场景性能与质量验收。

[开发版接入指南](docs/v1-engine.md) · [Rust 示例](crates/bq-engine/examples/stream.rs) · [技术方案](docs/BQEngine-技术方案-v1.0.md) · [任务与实测](docs/task.md) · [内置源码及许可](THIRD_PARTY_NOTICES.md)

## 特性说明

- **两种执行路径**　`bqengine run` 保留单流接口。`bqengine request`、`bqengine serve` 和 `bq_engine::Engine` 使用从 Splash 1.9.3 移植的批处理计算图。两条路径均可在同一进程中直接调用。
- **多模型与多量化格式**：支持九个模型变体以及 GGUF v3、Safetensors 权重格式，覆盖 F32、F16、BF16、Q2_0、Q4_0、Q8_0、Q4_K、Q5_K、Q6_K、IQ1_S、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ4_NL、IQ4_XS、NVFP4 等矩阵类型。
- **并发、流式与协议 API**：提供并发请求、流式输出、多模态输入、结构化输出与工具参数支持，内置 `responses` 等协议校验与张量布局检查（`describe`）。
- **投机解码与分块 Metal 内核**：支持 DFlash2 草稿匹配；在满足 macOS 26 及以上、Metal 4 与 Apple9 双元素矩阵布局条件时，可为 Inkling-2-Mini 与 Qwen4-35B-A3B 启用分块 Metal 内核（支持 `auto` / `tiled` / `standard` 切换）。
- **前缀缓存与长上下文**：支持 RAM 与 SSD 前缀缓存、按配置隔离、校验与恢复；Qwen4 支持 PLE、DeltaNet、封存页增量快照、后台异步写入以及最长 132096 上下文。
- **内置自检与基准对照**：内核源码嵌入二进制并由系统 Metal 运行时编译，支持 `doctor` 自检、单算子 `bench` 基准以及离线/成对回归与对照工具。

## 快速开始

使用满足扩展计算图要求的 Apple Silicon Mac、macOS 26.4 或更高版本、Apple GPU 家族 9 或以上、稳定版 Rust 与 Xcode 命令行工具。首次构建需要获取 Cargo 依赖。下列命令不使用模型。

```sh
cargo build --release --locked -p bq-engine -p bq-cli
target/release/bqengine models
printf '%s\n' '{"input":"你好"}' | target/release/bqengine validate --protocol responses
```

`bqengine describe` 检查主模型、视觉组件与草稿的本地张量布局。`bqengine request` 和 `bq_engine::Engine` 共享并发、流式和多模态路径。`bqengine run` 保留直接 GGUF 单流路径及原基准协议。

## 启动 HTTP 服务

服务默认监听 `127.0.0.1:8080`。可以直接指定公开 Hugging Face 仓库和 GGUF 量化版本。优先使用本地缓存，缺少权重时自动下载。添加 `--offline` 可禁止联网。

```sh
target/release/bqengine serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --model-name local
```

也可以将 `MODEL` 和 `DRAFT` 分别设为本地主模型路径和匹配的 DFlash2 目录。

```sh
target/release/bqengine serve --model "$MODEL" --draft "$DRAFT" --model-name local --lanes 4
```

默认根据模型和设备预算确定上下文，输出上限为扣除提示后的剩余空间。KV 按需分配。默认启用临时 SSD 缓存，自动配额最高 32 GiB，可用 `--ssd-mib 0` 关闭。通过 `GET /health` 可查看实际上下文、缓存配额与并发情况。

在另一个终端请求流式输出。

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

同一进程也提供 `/v1/responses` 和 `/v1/messages`。省略 `stream` 或设为 `false` 可一次获取完整 JSON。认证、请求示例和 SSE 事件见[HTTP 服务指南](docs/v1-engine.md#http-服务)。

更多文档见：[引擎指南](docs/v1-engine.md) · [Inkling-2-Mini 单流运行](docs/inkling-run.md) · [Qwen4 本地生成与缓存](docs/qwen4-run.md) · [自检、单算子基准与对照测试](docs/benchmarks.md)。
