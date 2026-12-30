# BQEngine 技术方案 V1.0

BQEngine 是面向 Apple Silicon 的 **Rust + Metal 底层推理引擎**，优先支持 Qwen4 和 DFlash2。

[V1.0 开发版](v1-engine.md)交付可独立编译、供其他程序调用的推理库，保留 CLI 用于本地推理、诊断和基准测试。界面、应用打包、安装和自动更新均由接入方负责。性能和输出质量继续按同配置的 Splash 1.9.3 验收。

## 一、项目定位

| 项目 | 规划 |
|---|---|
| 项目名称 | BQEngine |
| 开发目录 | `~/Documents/code/mydev/bqengine` |
| 开发语言 | Rust + Metal Shading Language，内置扩展图采用 C++20 与 Objective-C++ |
| 对标项目 | [Splash 1.9.3](https://github.com/incoai/splash/releases/tag/1.9.3) |
| 首要平台 | macOS Apple Silicon |
| 首要模型 | Qwen4-35B-A3B |
| 推测解码 | DFlash2 |
| 模型格式 | GGUF、MLX、Safetensors |
| Python 依赖 | 无 |
| Splash 运行时依赖 | 无 |
| 对外接口 | Rust 推理 API、CLI，支持 OpenAI 和 Anthropic 格式适配 |
| 性能目标 | 同等条件下 ≥ Splash |

### 当前开发设备

已经核实本机环境。

| 硬件 | 配置 |
|---|---|
| 芯片 | Apple M4 Pro |
| CPU | 12 核 |
| GPU | 16 核 |
| 统一内存 | 64 GiB |
| Metal | Metal 4 |
| 可用磁盘 | 约 511 GiB |

首期直接以这台设备作为开发和性能验收基准。

---

## 二、整体架构

```text
BQEngine
│
├── 引擎接口
│   ├── Rust 推理 API
│   ├── 请求和输出格式适配
│   └── 本地推理与诊断 CLI
│
├── 推理运行时（Rust）
│   ├── 请求调度
│   ├── Continuous Batching
│   ├── 流式输出
│   ├── 工具调用参数生成
│   ├── 结构化输出
│   └── 性能监控
│
├── 推理核心层（Rust 和内置计算图）
│   ├── 模型加载器
│   ├── Tokenizer
│   ├── Qwen4
│   ├── DFlash2
│   ├── 采样器
│   ├── 多模态处理
│   └── 计算图执行器
│
├── 内存与缓存层（Rust 和内置计算图）
│   ├── 统一内存管理
│   ├── KV Cache
│   ├── Prefix Cache
│   ├── SSD Cache
│   ├── PLE 按需加载
│   └── MoE 专家调度
│
└── 硬件加速层
    ├── Metal GPU
    ├── 自研 Metal Kernels
    ├── SIMD Group
    ├── 异步计算与数据传输
    └── ANE 可选加速
```

### 技术选型

| 模块 | 技术 |
|---|---|
| 核心语言 | Rust |
| GPU 计算 | Metal、MSL |
| Metal 调用 | objc2-metal 和内置 Objective-C++ 后端 |
| 异步运行时 | Tokio |
| CLI | Clap |
| 数据序列化 | Serde |
| 权重映射 | memmap2 |
| Safetensors | safetensors |
| 分词 | tokenizers + 自研适配 |
| 模板引擎 | MiniJinja |
| 结构化生成 | llguidance |
| 性能分析 | Instruments、Metal System Trace |

**引擎独立构建和运行。** Rust 提供进程内 API、请求管理和直接 GGUF 执行路径。扩展模型、批处理和高级缓存保留从 Splash 1.9.3 直接移植的 C++20、Objective-C++ 与 Metal 源码，随 Cargo 静态构建。来源、修改和授权见[内置计算图说明](../crates/bq-models/native/README.md)。不依赖外部 Splash、llama.cpp、MLX 或 Python 运行时。MLX 4bit 是权重格式。

GPU 内核使用 MSL。Rust 管理请求生命周期、输入、流式事件和取消。直接路径由 Rust 编排 GPU 命令。扩展路径通过进程内类型化接口调用批处理器、模型执行图和内存管理器。

---

## 三、Qwen4 原生推理

首期重点支持 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)。

Qwen4 采用混合注意力与 MoE 架构，对推理引擎的要求明显高于普通 Transformer。

| 能力 | 实现计划 |
|---|---|
| Gated DeltaNet | 原生 Metal 算子 |
| Qwen Sparse Attention | 稀疏注意力内核 |
| MoE | 专家路由及分组矩阵计算 |
| N-gram Embedding | PLE 大表按需读取 |
| Gated Residual | 门控残差融合 |
| 长上下文 | 分页缓存与 SSD 扩展 |
| 思考模式 | 支持 reasoning_effort |
| 多模态 | 匹配视觉投影后接收图片和 PDF，效果待实测 |
| Tokenizer | 原生兼容 Qwen4 分词及对话模板 |

### 首批模型

| 模型 | 优先级 |
|---|---|
| Qwen4-35B-A3B GGUF UD-Q4_K_M | P0 |
| Qwen4-35B-A3B MLX 4bit | P0 |
| Qwen4-35B-A3B GGUF 其他量化 | P1 |
| Qwen4-35B-A3B BF16 | P1 |
| Qwen4-35B-A3B FP8 | P1 |

先完成两种主流 4bit 模型，建立性能基准，再扩展其余量化格式。

---

## 四、DFlash2 推测解码

DFlash2 是本项目最重要的性能模块之一。

默认配对模型为 [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)，同时兼容旧版 RadixArk 草稿模型。

### 运行流程

```text
用户输入
   │
   ▼
Qwen4 主模型 Prefill
   │
   ├── 提取指定层隐藏状态
   │
   ▼
DFlash2 草稿模型
   │
   ├── 一次预测多个候选 Token
   ├── 候选路径选择
   └── 构建验证树
   │
   ▼
Qwen4 主模型并行验证
   │
   ├── 接受正确 Token
   ├── 拒绝错误候选
   └── 回滚未接受的模型状态
   │
   ▼
流式返回已确认 Token
   │
   └── 继续下一轮
```

### 核心功能

- 自动识别主模型并匹配草稿模型。
- 默认离线查找本地路径和缓存。启用自动下载时获取缺失草稿，支持指定提交和完整性校验。
- 校验主模型与草稿模型的结构、层数和隐藏状态兼容性。
- 支持动态验证行数。
- 支持候选树并行验证。
- 支持历史文本复制加速。
- 支持草稿接受率统计。
- 支持主模型独立推理，用于正确性与性能对照。

Splash 已经具备动态验证行数和候选树验证能力，需要完整覆盖其行为。[上游草稿模型说明](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/docs/models.md#drafts)

尤其需要保证拒绝候选时，KV Cache、DeltaNet 循环状态、卷积状态和草稿模型状态能够同步回滚。

---

## 五、性能优化方案

**Rust 重写本身不能保证比 Splash 更快。** 决定性能的主要因素是 Metal 内核、内存带宽利用率、计算调度和推测解码效率。

因此从第一阶段开始就进行性能对照。

### 1. Metal 计算内核

重点实现以下算子。

```text
Metal Kernels
├── MatMul / GEMV / GEMM
├── Quantized MatMul
├── Fused Dequant + MatMul
├── RMSNorm
├── RoPE
├── Flash Attention
├── Sparse Attention
├── Gated DeltaNet
├── MoE Grouped GEMM
├── Top-K Routing
├── DFlash2 Verification
└── GPU Sampling
```

优化方向包括：

- 量化解码与矩阵计算融合。
- 减少中间 Tensor 写回。
- 充分利用 SIMD Group。
- 根据 GPU 型号选择计算分块。
- 减少 CPU 与 GPU 同步等待。
- 预编译常用计算内核。
- 复用 GPU Buffer 和 Command Buffer。
- 对不同验证行数选择专用计算内核。

### 2. 内存管理

采用 Apple Silicon 统一内存架构进行优化。

```text
64 GiB Unified Memory
│
├── 主模型权重
├── DFlash2 草稿权重
├── KV Cache
├── DeltaNet State
├── GPU 临时计算空间
├── 热点专家及 PLE 缓存
└── 系统预留内存
```

支持以下策略：

- 权重 mmap 映射。
- 热点数据常驻。
- 冷数据按需读取。
- SSD 专家权重预取。
- 动态内存预算。
- 内存压力下自动回收缓存。
- 避免无控制的系统 Swap。

Qwen4 的 PLE 表需要重点优化，上游也采用 SSD 按需读取方式降低内存占用。[Splash 内存管理说明](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/docs/server.md#ple-table-streaming)

### 3. 多级缓存

| 缓存 | 用途 |
|---|---|
| KV Cache | 加速连续生成 |
| Prefix Cache | 复用相同提示词和历史上下文 |
| SSD Cache | 跨会话、跨进程恢复上下文 |
| Expert Cache | 缓存高频 MoE 专家 |
| PLE Cache | 缓存高频 N-gram 表数据 |
| Pipeline Cache | 避免重复编译 Metal 内核 |

缓存按照模型版本、量化方式、上下文配置和用户隔离标识进行区分，避免错误复用。

### 4. 并发调度

- Continuous Batching。
- Chunked Prefill。
- Prefill 与 Decode 分离调度。
- 多请求共享计算。
- 动态推测解码预算。
- 请求取消与资源回收。
- 长短请求公平调度。
- 内存不足时自动限制并发。

---

## 六、性能验收标准

这是本项目的**硬性发布条件**。

以 [Splash 1.9.3](https://github.com/incoai/splash/releases/tag/1.9.3) 为首个固定对照版本。

### 性能目标

| 指标 | 最低验收标准 | 优化目标 |
|---|---:|---:|
| 单请求解码速度 | ≥ 100% | 110%～120% |
| Prefill 速度 | ≥ 100% | 110%～125% |
| 首 Token 延迟 | ≤ 100% | ≤ 90% |
| 端到端耗时 | ≤ 100% | ≤ 90% |
| 多并发吞吐 | ≥ 100% | 120%～150% |
| 长上下文生成速度 | ≥ 100% | ≥ 110% |
| 峰值内存 | 以不增加为目标 | 降低 10% |
| 输出质量 | 不降低 | 保持一致 |

以上百分比均相对于同配置的 Splash。已有的[开发与性能记录](task.md)按模型和场景分别报告，完整发布矩阵仍待验收。

### 基准测试矩阵

| 测试项 | 测试配置 |
|---|---|
| 主模型 | Qwen4-35B-A3B |
| 量化 | GGUF UD-Q4_K_M、MLX 4bit |
| 草稿模型 | 同一份 DFlash2 BF16 |
| 输入长度 | 512、8K、32K、128K |
| 扩展上下文 | 256K～1M，按设备实际容量验证 |
| 输出长度 | 64、256、1024 Token |
| 并发数 | 1、2、4、8、16 |
| 内容 | 中文、英文、编程、数学推理 |
| 缓存 | 冷缓存、热缓存、SSD 恢复 |
| 推测解码 | auto、all |
| 采样 | Greedy、随机采样 |

### 测试原则

1. 同一台设备、同一份模型权重、同样的量化精度。
2. 相同输入 Token、上下文长度、采样配置和内存预算。
3. 每个热态场景至少预热 3 次，正式测试至少 10 次。
4. 使用独立客户端交替运行 Splash 和 BQEngine。
5. 只统计最终确认输出的 Token，排除被拒绝的草稿 Token。
6. 分别统计中位数、P95 延迟及测量误差。
7. 每个正式支持的场景独立验收，禁止用平均成绩掩盖性能回退。

原版 Splash 的 `auto` 和 `all` 都使用草稿模型，因此正式对照必须保持双方均启用 DFlash2。

**性能未达标时，只能作为实验版本交付，继续优化，不能宣布完成。**

---

## 七、引擎接口与调用边界

### Rust 推理 API

接入方在进程内调用引擎。使用方法见[引擎接入指南](./v1-engine.md)，验证范围见[开发记录](./task.md)。

| 能力 | 引擎职责 |
|---|---|
| 模型与资源 | 加载、校验和释放主模型与草稿，配置上下文长度和内存预算 |
| 输入处理 | 分词、计数、套用对话模板，接受原始 token ID |
| 推理与调度 | 提交并发请求，流式返回已确认的 token，取消请求并回收资源 |
| 结构化输出 | 按 JSON Schema 约束生成，返回工具名和参数，由调用方执行工具 |
| 状态与指标 | 查询运行状态、缓存和内存用量，清理缓存，读取耗时与草稿接受率 |

### 协议适配

`bq-api` 适配 OpenAI Chat Completions、Responses 和 Anthropic Messages 的请求、流式事件与用量字段。宿主程序负责 HTTP 或 Unix Socket 监听、认证和 SSE 传输。BQEngine 本身无需监听网络端口。

### 本地命令行

以下命令使用本地权重。`MODEL` 指向 GGUF 文件或第一分片，`DRAFT` 指向匹配的 BF16 草稿目录。

```bash
# 检测硬件环境
bqengine doctor

# 检查权重和分词
bqengine inspect "$MODEL"
bqengine tokenize --model "$MODEL" --chat --prompt '你好'

# 本地推理
bqengine run --model "$MODEL" --draft "$DRAFT" --prompt '你好'

# 合成矩阵基准，整模对照见 README
bqengine bench --synthetic
```

---

## 八、工程目录设计

以下是 Cargo Workspace 的目标模块划分，当前已接入的模块见 [Cargo.toml](../Cargo.toml)。

```text
bqengine/
├── Cargo.toml
├── Cargo.lock
├── crates/
│   ├── bq-core/             # 基础类型
│   ├── bq-tensor/           # 张量与内存管理
│   ├── bq-metal/            # Metal 设备与计算调度
│   ├── bq-ops/              # 推理算子
│   ├── bq-formats/          # GGUF、Safetensors
│   ├── bq-tokenizer/        # 分词与对话模板
│   ├── bq-models/           # 架构、资源和调度桥接
│   │   ├── bridge/
│   │   └── native/          # bq-graph-sys 和内置 Metal 计算图
│   ├── bq-dflash/           # DFlash2 推测解码
│   ├── bq-sampling/         # 采样器
│   ├── bq-cache/            # 多级缓存
│   ├── bq-scheduler/        # 并发调度
│   ├── bq-vision/           # 多模态
│   ├── bq-hub/              # 可选的模型定位与下载
│   ├── bq-engine/           # 推理运行时
│   ├── bq-api/              # 推理接口与协议格式适配
│   └── bq-cli/              # 本地推理、诊断和基准测试
├── kernels/
│   ├── metal/
│   ├── quant/
│   ├── attention/
│   ├── moe/
│   ├── delta/
│   └── dflash/
├── benchmarks/
├── tests/
└── docs/
```

推理库独立编译，CLI 和协议适配模块共享同一套推理逻辑。

---

## 九、版本迭代计划

| 版本 | 开发内容 | 验收目标 |
|---|---|---|
| V0.1 | Rust 工程、Metal、权重加载、基准工具 | 能读取真实权重并对照核心算子性能 |
| V0.2 | Qwen4 原生推理 | 实现正确的完整文本生成 |
| V0.3 | DFlash2 推测解码 | 自动匹配、并行验证、无损生成 |
| V0.4 | 性能专项优化 | Qwen4 单请求性能达到或超过 Splash |
| V0.5 | KV、Prefix、SSD、PLE 缓存 | 长上下文及缓存性能达标 |
| V0.6 | 并发调度、推理 API、工具调用与结构化输出 | 支持流式输出和取消，多并发吞吐达到或超过 Splash |
| V0.7 | 扩展模型家族与量化格式 | 覆盖 Splash 支持的其他模型 |
| V0.8 | 图片、PDF、视频等多模态 | 对齐上游对应模型能力 |
| V1.0 | 底层推理引擎发布验收 | V0.1 至 V0.8 的引擎能力齐备，推理库可独立集成，逐场景通过第六节性能与质量验收 |

以上验收还需覆盖 Qwen3.8、Qwen3.6、Qwen3.5、Muse Glimmer、Mistral 5 Nano、Inkling 2 和 Flint，以及各自适用的缓存和适配器能力。[上游模型支持清单](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/docs/models.md)

---

## 十、与宿主程序的关系

BQTrain、bqAgent 等宿主程序可调用 BQEngine，负责模型库、会话管理和用户交互。BQEngine 负责模型执行、请求调度与推理状态管理。引擎的构建、测试和发布均可独立完成。

---

## 十一、建议的开发顺序

建议优先完成三个关键验证。

1. **Metal 算子性能验证**  
   使用真实 Qwen4 量化权重，对照 Splash 的矩阵计算、MoE、稀疏注意力和 DeltaNet 性能。

2. **Qwen4 正确性验证**  
   在固定输入和计算配置下对比 Tokenizer、各层输出、Logits 和生成结果。

3. **DFlash2 端到端性能验证**  
   验证草稿接受率、状态回滚、实际生成速度和输出质量。

上述验证结果与尚未通过的验收项记录在 [docs/task.md](./task.md)。
