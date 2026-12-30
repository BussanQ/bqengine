# Qwen4 的 Metal 分块实现

本目录直接移植 [Splash 1.9.3 的 runtime 源码](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime)，固定提交 `0f6074d4fb75d46f692ba410fe993916ae7b6cec`。保留上游的 [Apache 2.0 许可证](LICENSE)和 [ggml 第三方声明](THIRD_PARTY_NOTICES)。各 Metal 文件头说明来源和本地改动。

Rust 在构建时嵌入源码，在运行时用系统 Metal 编译。BQEngine 自行装载权重、管理内存、运行验证和保存缓存。推理无需安装 Splash。对照基准另外启动独立的 Splash 进程。

## 启用条件

`bqengine run --qwen-kernels auto` 在以下条件同时满足时启用分块实现。

- Qwen4-35B-A3B 文本模型的 40 层张量符合 [XL 布局检查](../../../crates/bq-metal/src/text/gpu/qwen_tiles.rs)。本机实测为 Unsloth UD-Q4_K_XL 双分片。以每个张量的类型、维度和分组为准，文件名不参与选择。
- 使用 `--activations bf16 --kv-format bf16`。激活的 CLI 默认值仍为 FP32。
- macOS 26 及以上，支持 Metal 4 和 Apple9 的双元素矩阵布局。Apple10 的矩阵布局不同，即使声明兼容 Apple9 也沿用标准实现。

`tiled` 要求满足上述条件，缺少条件会报错。`standard` 保留原投影和采样路径。启动日志中的 `qwen_kernels` 是最终选择。Rust 端通过 [Session::load_with_kernels](../../../crates/bq-metal/src/text/mod.rs) 的 `QwenKernels` 参数选择策略，`uses_packed_tiles()` 返回实际路径。已有的 `load_with_activations` 使用自动选择。

## 源码对应关系

以下上游 Metal 路径相对于 [runtime/metal/kernels](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels)。Qwen4 和 Inkling 共用 [GGUF 绑定](../../../crates/bq-metal/src/text/gpu/gguf_tiles.rs)与[投影内核](../../inkling/splash/README.md)。每个模型只编译自己的计算图。

| BQEngine | 上游来源 | 本地处理 |
|---|---|---|
| [packed](packed.metal)、[column](column.metal) | `shared/gguf_linear.metal`、`decode/linear_gguf_column.metal`、`common/gguf_column_tile.h` | 按每 64 个输出通道重排量化码。预填充合并共享输入的两路或三路投影，每组处理 32 或 48 行。解码用寄存器表和分段求和。提示的最后一个输出另走单行列计算 |
| [hyper](hyper.metal)、[ple](ple.metal) | `shared/hyper_connection.metal`、`shared/ngram_embedding.metal` | 保持四路 FP32 残差。合并前一分支的写回与归一化，将门控与投影合并，保留 BQEngine 的 PLE 查询及历史环 |
| [route](route.metal)、[experts](experts.metal) | `shared/moe.metal`、`shared/moe_gguf.metal`、`common/moe_gguf_expert_tile.h` | 256 个路由专家每行选 8 个，另加 1 个共享 Q8_0 专家。支持 Q4_K → Q5_K、Q4_K → Q6_K 和 Q5_K → Q6_K。按专家分组并记录反向索引。验证时一次间接派发串联 gate、up、激活和 down |
| [gdn](gdn.metal)、[gdn_decode](gdn_decode.metal) | `prefill/gdn_blocks_alu.metal`、`common/gdn_decode.h`、`common/gdn_solve.h` | 30 个循环层按 16 行分块预填充，保留 FP32 状态和校正量。每层只更新一份已提交矩阵，锚点立即生效，其余行按保留掩码在下一轮合入 |
| [attention](attention.metal)、[index](index.metal) | `shared/attention_qkv.metal`、`shared/sparse_attention.metal`、`shared/block_indexer.metal`、`common/radix_select.h` | 10 个稀疏注意力层沿用 BQEngine 的连续 KV。每 4 个 token 合并一个索引键。预填充用 MPP 计算分数，按基数选出最多 512 个完整块，并保留当前未满的块。四行共享候选列表，各自使用独立的可见掩码 |
| [tree_index](tree_index.metal) | `shared/block_indexer.metal` 的 `indexer_score_tree_body`、`block_indexer_select_tree` 及 [BlockIndexer.cpp](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/ops/BlockIndexer.cpp) | 每棵树最多 8 行，四个查询头共享历史块的读取和矩阵计算。单独计算分支完成的最多两个块，按祖先位置读取。按行选择 512 个完整块，同分保留较早的块，最后按时间顺序展开位图 |
| [draft](draft.metal)、[draft_attention](draft_attention.metal) | `decode/draft.metal`、[DFlashDraft.cpp](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/model/DFlashDraft.cpp)、`model/QwenHybridLayout.hpp` | 保留 2048 个 token 的草稿窗口，注意力分四段。由锚点和最多 63 个历史 ID 选择词表前 95744、148288 或 248000 项，再加末尾 320 个特殊项。只缩小草稿候选范围，排名后映射回原始 ID。主模型始终使用完整 248320 项 |
| [selector](../../../crates/bq-dflash/src/selector.rs)、[sampling](../../inkling/splash/sampling.metal) | `decode/sampling.metal`、`model/VerifyBudget`、`model/LookupProposals`、`model/StepCosts` | 单请求固定先验，合并查表与草稿提议。正温度采样按种子、逻辑位置和词元共享指数噪声 |

## 数值与缓存边界

- 主模型量化码与元数据在加载时重排，`mapped_expert_bytes=0`。启动时的 `draft=dflash2-bf16` 表示输入文件。分块实现将草稿投影转为每 64 个权重一组的仿射 4 位格式，日志为 `draft_projection=af4g64`。原始文件保持不变。
- 参考 [Splash 的权重驻留策略](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/Residency.hpp)，把草稿投影和两张 BF16 候选筛选表放入 `MTLResidencySet`。长提示处理期间，部分草稿权重会较长时间没有访问。BQEngine 只在预填充命令上声明这组缓冲区，避免第一轮草稿重新等待权重可用。集合创建失败时沿用 Metal 的隐式驻留。
- 预填充和解码的注意力分别用 8 组与 4 组 SIMD。解码时把同一段的两个 KV 头排到相邻线程组，归并顺序不变。两个内核按实际大小动态绑定线程组暂存区，分别为 22960 和 18064 字节。Metal 源码静态核对这两个长度。验证时每个候选只读自己的祖先，兄弟分支互不可见。
- BQEngine 的验证与关闭草稿的解码按同一顺序更新循环状态。分支回到锚点后只重算自己的祖先。15 行的历史复制按 8 行和 7 行拆开，跨段预测也经过主模型验证。每个实际执行的验证批次记一次 `cycles`，跨段命中的候选只记一次 `accepted`。
- 最多 64 行的初始提示可对总行数不超过 2 的专家使用按列分组求和。大专家余下的 1 至 2 行和较长提示的所有专家保持与矩阵分块相同的累加顺序。这样并行分组时的行顺序和续写时的专家访问次数变化不会改变结果。
- 预填充每批上限为 2048。只在最后一批计算末层最后一行的前馈和输出头，仍写入完整的注意力状态及所需草稿特征。延长已缓存提示时，长度不超过 64 的前缀从头重算，较长前缀只重算最后未满 16 行的部分。完整命中不重算。未对齐的长提示检查点额外保存该分块开始时的循环矩阵。已封存的 1024 行 KV 页继续共享。
- 流式请求参考 [Splash 的后台写入策略](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/engine/WriteBehind.cpp)。[BQEngine 的缓存实现](../../../crates/bq-cache/src/prefix.rs)在主线程完成导出，最多允许最后一份 SSD 快照在解码中写盘。中间检查点仍同步保存，方便下一段复用。工作线程只持有 CPU 数据，写盘成功后才公布新的缓存条目。CLI 在返回完成标记前等待写入并传播错误。Rust 调用方可用 `begin_streaming` 和 `finish_cache_write`，原有 `begin` 保持同步。
- 标准和分块实现分别保存快照。不同内核的浮点舍入、候选树与采样会影响输出。用同一路径的主模型逐 token 核对推测解码，使用固定候选树另测验证成本。

## 模块验证

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --release --frozen -p bq-metal --lib -- \
  text::gpu::qwen_tiles:: text::checkpoint:: --test-threads=1
```

真机生成、缓存及性能测试见[运行说明](../../../README.md#生成回归和独立对照)和[逐场景报告](../../../docs/qwen4-splash.md)。
