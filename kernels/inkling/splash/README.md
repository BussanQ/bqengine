# Inkling 的 Metal 分块实现

本目录移植自 [IncoAI Splash 1.9.3](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime)，固定提交 `0f6074d4fb75d46f692ba410fe993916ae7b6cec`。各 Metal 文件头记录来源及修改。上游的 [Apache 2.0 许可证](LICENSE)和 [ggml 的第三方声明](THIRD_PARTY_NOTICES)随源码保留。[候选选择器](../../../crates/bq-dflash/src/selector.rs)也按这份上游版本移植。

[共享 GGUF 投影](../../../crates/bq-metal/src/text/gpu/gguf_tiles.rs)和 [Inkling 绑定与调度](../../../crates/bq-metal/src/text/gpu/inkling_tiles.rs)在构建时嵌入源文件，运行时用 Metal 4 编译。Rust 负责校验尺寸和偏移、分配缓冲区、编排推理及管理缓存。推理不需要安装 Splash，也不会加载其二进制、模型缓存或 Python 包。只有对照测试会启动独立的 Splash 进程。

## 如何选择

`bqengine run --inkling-kernels auto` 是默认选项。在 macOS 26 及以上、Metal 4 和 Apple9 双元素矩阵布局上，同时使用 `--activations bf16 --kv-format bf16` 时，Inkling-2-Mini UD-IQ1_S 会使用本目录。Apple10 也可能声明支持 Apple9，矩阵布局不同，当前走原路径。本次实测设备为 Apple M4 Pro。

- 指定 `tiled` 强制启用，设备或精度不匹配时明确报错。指定 `standard` 可以在相同 BF16 激活和 KV 设置下使用旧路径。CLI 的激活默认值仍是 FP32。
- 日志的 `draft=dflash2-bf16` 描述输入文件。`draft_projection=af4g64` 描述分块路径实际使用的草稿投影，`bf16` 表示保留原草稿投影，`off` 表示未启用草稿。
- Rust 调用方使用 [Inkling::load_with_kernels](../../../crates/bq-metal/src/text/inkling/mod.rs) 选择策略，通过 `uses_packed_tiles()` 查询实际路径。原有 `load` 使用自动选择。
- 两条路径分开存放前缀快照。改变内核会改变中间精度、归约和采样方式，即使使用相同种子也可能得到不同文本。验证推测解码时，关闭草稿的参考运行必须使用相同主模型路径。

## 上游代码与本地适配

以下路径以固定版本的 [runtime/metal](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal) 为基准，具体头文件见各文件开头。

| 本地文件 | 主要上游实现 | 在 BQEngine 中的处理 |
|---|---|---|
| [tables](tables.metal)、[formats](formats.metal) | `abi/QuantFormat.h`、`abi/QuantTables.h`、`kernels/common/quant_formats.h` | 保留格式编号、码本和分组元数据。Rust 仅接受已适配的格式与形状 |
| [repack](repack.metal) | [gguf_repack.metal](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels/shared/gguf_repack.metal)、[GgufPreparation.cpp](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/model/GgufPreparation.cpp)、[DraftCheckpoint.cpp](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/model/DraftCheckpoint.cpp) | 每 64 个输出通道重排量化码，主码、辅码及元数据合用一个分配。直接转换 GGML NVFP4。草稿投影每 64 个 BF16 权重量化成 4 位仿射码，拒绝非有限值，保留原文件 |
| [register](register.metal)、[staging](staging.metal) | [linear_gguf_sgmatrix.metal](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal)、`kernels/shared/gguf_linear.metal`、`gguf_column_tile.h`、`gguf_staged_tile.h` | 单请求解码用 8 行输入转置、合并投影和分段 FP32 累加。预填充以 16 行为单位安排 48 行和 32 行计算。词表头输出 FP32 |
| [dense](dense.metal)、[normalization](normalization.metal) | `kernels/shared/gguf_float.metal`、`normalization.metal`、`kernels/common/rms_inverse.h` | 小型稠密投影分 8 段累加。路由权重仅在可精确表达时收窄。词嵌入在 RMS 归一化前先舍入到 BF16 |
| [experts](experts.metal) | [moe_gguf.metal](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels/shared/moe_gguf.metal)、`kernels/shared/moe.metal` | 固定 128 个专家、每行 8 条路由。按专家分组，解码在一次派发中串联 gate/up、软截断激活和 down。预填充时，8 个 SIMD 组各复制一条路由。批次达到 1024 行时，每个专家的矩阵分块上限从 32 提至 48 行 |
| [gates](gates.metal)、[convolution](convolution.metal) | `block_residual_mix.metal`、`message_gate.metal`、`short_convolution_row.h`、[short_convolution.metal](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels/shared/short_convolution.metal) | 48 次访问分别保留卷积历史。长于 8 行的提示按每线程 4 个通道、每块 16 行计算短卷积。只有首块读取环形缓冲区的历史，由相同线程写入最后 3 行，避免覆盖尚在读取的历史 |
| [relative](relative.metal) | [relative_attention_part.h](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels/common/relative_attention_part.h)、`relative_attention_store.h`、`matmul_lanes.h` | 适配每次访问独立的环形 KV。预填充按绝对位置对齐 32 个查询，解码按 128 个历史位置分段。同页分支共用历史，跨页时只重排相关的末尾页。预填充与解码分别限制线程组内存 |
| [sampling](sampling.metal)、[selector](../../../crates/bq-dflash/src/selector.rs) | [sampling.metal](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels/decode/sampling.metal)、[VerifyBudget.hpp](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/model/VerifyBudget.hpp)、[LookupProposals.hpp](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/model/LookupProposals.hpp)、[StepCosts.cpp](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/model/StepCosts.cpp) | 按绝对位置和候选 token 生成共享采样噪声。合并历史后缀和草稿的候选，按先验接受概率排序。单请求用固定成本曲线，未接入服务端多请求调度和在线拟合 |

## 线程组内存

相对注意力按预填充、链式解码和树验证分别编译。预填充同时处理 32 个融合查询和两页 KV。解码最多处理 8 个 token 的 24 个查询和四页 KV。两种情况都计算 48 列偏置。解码的查询跨度最多为 7 个位置，每页有 32 个 token，按 8 列对齐只需保存 40 列。只有树验证需要为每个候选单独保留权重。

每种配置用静态断言将线程组缓冲区限制在 16 KiB。Metal 着色器验证需要额外的内存记录访问情况。下面的模块测试同时打开 Metal API 和着色器验证，检查分支、窗口回绕、分段预填充和不同专家块大小下的输出。

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --frozen --release -p bq-metal --lib -- text::gpu::inkling_tiles:: --test-threads=1
```

## 保持结果稳定

相同 token 在单步推理和树验证中可能与不同数量的行共享专家。上游小矩阵实现每 32 个输入先得到局部和，再累加到总和。实测这会让同一个 token 的 logit 随同行数变化。本地小矩阵内核沿 K 维连续累加，保持与此设备的 `matmul2d` 相同的顺序。注意力也按逻辑祖先顺序累加分母，避免兄弟行的位置改变已确认 token 的结果。

[模块测试](../../../crates/bq-metal/src/text/gpu/inkling_tiles/tests.rs)覆盖独立反量化参考、草稿量化码、专家路线、分支、窗口回绕、长历史分段和采样。结合 [实测记录](../../../docs/task.md#inkling-2-mini-直接采用-splash-内核)阅读。跨引擎的文本一致率、同一引擎开关草稿的正确性和单轮性能分别统计。
