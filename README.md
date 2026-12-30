# BQEngine

BQEngine 是面向 Apple Silicon 的本地推理库和 CLI。Rust 负责宿主接口、请求管理、分词、约束、协议和媒体处理。项目保留直接调度 Metal 的 Rust 单流实现，并内置从 Splash 1.9.3 移植的扩展计算图和批处理代码。构建和运行都不需要外部 Splash、MLX 或 Python。

**当前为 `1.0.0-dev`。** V1.0 开发版已接入并发 API、九个模型变体、GGUF 和 Safetensors、草稿匹配、结构化输出、工具参数和多模态输入。本轮未执行模型推理。此前的 Qwen4 XL 和 Inkling IQ1_S 数据只对应原有路径。正式版待逐场景性能与质量验收。

[开发版接入指南](docs/v1-engine.md) · [Rust 示例](crates/bq-engine/examples/stream.rs) · [技术方案](docs/BQEngine-技术方案-v1.0.md) · [任务与实测](docs/task.md) · [内置源码及许可](THIRD_PARTY_NOTICES.md)

## 快速开始

使用满足扩展计算图要求的 Apple Silicon Mac、macOS 26.4 或更高版本、Apple GPU 家族 9 或以上、稳定版 Rust 与 Xcode 命令行工具。首次构建需要获取 Cargo 依赖。下列命令不使用模型。

```sh
cargo build --release --locked -p bq-engine -p bq-cli
target/release/bqengine models
printf '%s\n' '{"input":"你好"}' | target/release/bqengine validate --protocol responses
```

`bqengine describe` 检查主模型、视觉组件与草稿的本地张量布局。`bqengine request` 和 `bq_engine::Engine` 共享并发、流式和多模态路径。`bqengine run` 保留直接 GGUF 单流路径及原基准协议。模型文件和缓存选项见[引擎指南](docs/v1-engine.md)。

## 无模型自检

内核源码嵌入二进制，由系统 Metal 运行时编译。下面是按模块运行的检查。

```sh
cargo test -p bq-engine --lib fixtures
cargo test -p bq-api --lib
cargo test -p bq-dflash --lib
cargo test -p bq-cache --lib
cargo test -p bq-metal --lib text:: -- --test-threads=1
cargo run --release -- doctor
cargo run --release -- bench --synthetic
```

`doctor` 会实际运行一次 3 × 512 的 GEMV。`bench --synthetic` 使用固定种子 42 生成 4096 × 4096 的量化矩阵。两个命令都要求 Metal 可用，失败时不会静默切换到 CPU。

## Inkling-2-Mini UD-IQ1_S

此路径针对 Unsloth 的 `inkling2_loop` 文本权重和 [incoai BF16 DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)。[主模型](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1)与草稿文件合计约 8.75 GB。无需视觉投影器或 DSpark。其他量化和旧的 `inkling2` 布局未验证。

分块路径直接移植了 [Splash 1.9.3 的 Metal 实现](kernels/inkling/splash/README.md)。运行 BQEngine 只需本地模型和系统 Metal。分块实现沿用上游 [Apache 2.0 许可](kernels/inkling/splash/LICENSE)和 [ggml 声明](kernels/inkling/splash/THIRD_PARTY_NOTICES)。

| `--inkling-kernels` | 行为 |
|---|---|
| `auto`（默认） | macOS 26 及以上、Metal 4、Apple9 双元素矩阵布局、BF16 激活和 KV 同时满足时启用分块路径。其他配置沿用原路径 |
| `tiled` | 强制使用分块实现。条件不满足时返回错误。用本机 M4 Pro 做过验证 |
| `standard` | 使用原实现，保留 BF16 草稿投影，可在同一程序内做对照 |

CLI 默认激活仍为 FP32。下例显式选择 BF16 激活和 KV。启用分块内核后，启动日志会显示 `inkling_kernels=tiled`。启用草稿时，`draft=dflash2-bf16` 表示输入文件，`draft_projection=af4g64` 表示草稿投影已在内存中转成每组 64 个权重的 4 位格式。两种内核使用独立的前缀缓存，舍入和采样差异可能改变生成结果。

本机已有权重时可跳过下载。新环境只需以下三个文件，版本与实测记录一致。

```sh
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-IQ1_S.gguf \
  --revision 8078d149286eec7193795413b9e0643da6d11fa1
hf download incoai/Inkling-2-Mini-DFlash2 config.json model.safetensors \
  --revision 4f9088ea66c21f2b99ed657d1941c306b03e84d2
```

在项目根目录运行。示例使用 Hugging Face 的本地缓存路径。

```sh
HUB=${HF_HUB_CACHE:-${HF_HOME:-"$HOME/.cache/huggingface"}/hub}
MODEL="$HUB/models--unsloth--Inkling-2-Mini-GGUF/snapshots/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-IQ1_S.gguf"
DRAFT="$HUB/models--incoai--Inkling-2-Mini-DFlash2/snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2"
cargo build --release --locked -p bq-cli
BQ=./target/release/bqengine

"$BQ" run --model "$MODEL" --draft "$DRAFT" --activations bf16 --kv-format bf16 \
  --inkling-kernels auto \
  --verify-rows auto --max-memory-mib 16384 --max-tokens 160 \
  --prompt '1+1等于几？只输出数字。'

# 一条冷请求，逐项核对关闭草稿、auto 和 all。
python3 -B benchmarks/verify.py --model "$MODEL" --draft "$DRAFT" \
  --single --case code --tokens 512 --generate 64 --activations bf16 --memory 16384

# 需要本地 Splash 1.9.3。完整对照预热 3 轮，正式测 10 轮，输出文件名必须未使用。
python3 -B benchmarks/compare.py --model "$MODEL" --draft "$DRAFT" \
  --case code --tokens 512 --generate 64 --rows auto --cache cold \
  --context 8192 --memory 16384 --activations bf16 --record-text --out target/inkling-cold.jsonl

# 在相同设备和构建上单独比较 BQEngine 的草稿开关，逐个核对确认 ID。
python3 -B benchmarks/draft_gain.py target/inkling-cold.jsonl \
  --model "$MODEL" --draft "$DRAFT" --out target/inkling-gain.json
```

复现其余场景时，沿用上面的 `MODEL` 和 `DRAFT`。第一条命令只把代码冷请求的输出延长到 256 个 token。其余性能对照生成 64 个 token，短答案允许提前结束。重启 SSD 的每轮都会先建立缓存，再启动新进程计时。

```sh
python3 -B benchmarks/compare.py --model "$MODEL" --draft "$DRAFT" \
  --case code --tokens 512 --generate 256 --rows auto --cache cold \
  --context 8192 --memory 16384 --activations bf16 --record-text --out target/inkling-cold-256.jsonl
for cache in cold hot
do
  python3 -B benchmarks/compare.py --model "$MODEL" --draft "$DRAFT" \
    --case code --tokens 512 --generate 64 --rows all --cache "$cache" \
    --context 8192 --memory 16384 --cache-mib 1024 --activations bf16 \
    --record-text --out "target/inkling-512-all-$cache.jsonl"
done
python3 -B benchmarks/compare.py --model "$MODEL" --draft "$DRAFT" \
  --case zh --tokens 512 --generate 64 --rows auto --cache cold --temperature 0.65 --seed 71 \
  --context 8192 --memory 16384 --activations bf16 --record-text --out target/inkling-zh-sampled.jsonl
for cache in cold ssd
do
  python3 -B benchmarks/compare.py --model "$MODEL" --draft "$DRAFT" \
    --case code --tokens 8192 --generate 64 --rows all --cache "$cache" \
    --context 9216 --memory 16384 --cache-mib 1024 --activations bf16 \
    --record-text --out "target/inkling-8192-all-$cache.jsonl"
done
python3 -B benchmarks/verify.py --model "$MODEL" --draft "$DRAFT" --single \
  --case code --tokens 512 --context 8192 --generate 256 --memory 16384 --activations bf16
python3 -B benchmarks/verify.py --model "$MODEL" --draft "$DRAFT" --single \
  --case code --tokens 8192 --context 9216 --generate 64 --memory 16384 --activations bf16
python3 -B benchmarks/quality.py --model "$MODEL" --draft "$DRAFT" --rows all \
  --memory 16384 --activations bf16 --generate 64 --check-target --out target/inkling-quality.json
```

- 同一个 GGUF 混用多种权重格式，`inspect` 可列出各矩阵的真实类型。命令行指定的是完整单文件。草稿与 Qwen4 不通用，跨模型配对会拒绝运行。
- 单轮对话使用 Inkling 的系统和用户消息标记。即使关闭思考，模型也可能先生成一个思考段。普通对话只显示正文，输出上限包括模型实际生成的所有段。纯续写使用 `--raw`，管道和 `--trace` 保留原始 token。
- 48 次层计算分别维护缓存。局部注意力保留 1024 行，全局注意力按上下文上限分配，草稿窗口为 2048 行。快照包含这些有效行和短卷积尾部。只有 Qwen4 使用 PLE、DeltaNet 和封存页增量快照。Inkling 的 `shared_kv_bytes` 为 0 不代表前缀未命中。
- 参见[移植后的实测](docs/task.md#inkling-2-mini-直接采用-splash-内核)、[上一版优化](docs/task.md#inkling-2-mini-单轮优化)和[最初对照](docs/task.md#inkling-2-mini-性能对照)。每轮时间包括草稿、验证和收尾。比较每秒输出量时也要看生成内容和验证轮数。

## Qwen4 本地生成与缓存

Qwen4-35B-A3B UD-Q4_K_XL 已接入 [Splash 1.9.3 的 Metal 分块实现](kernels/qwen4/splash/README.md)。和 Inkling 共享 GGUF 投影与候选选择，使用独立的循环状态、稀疏注意力和专家内核。[性能与验证记录](docs/qwen4-splash.md)同时给出实际请求和固定候选树的结果。

| `--qwen-kernels` | 行为 |
|---|---|
| `auto`（默认） | 使用 BF16 激活与 KV，模型各层符合 XL 布局，设备支持 macOS 26 及以上、Metal 4 与 Apple9 双元素矩阵布局时启用分块内核。其他配置使用标准实现 |
| `tiled` | 强制启用分块内核。条件不满足时明确报错 |
| `standard` | 保留原来的投影、草稿和采样路径，可在相同的 BF16 配置下对照 |

**默认激活仍是 FP32。** 按下面的示例传入 `--activations bf16`，查看启动行中的 `qwen_kernels=tiled`。草稿文件是 BF16，分块路径在内存中将草稿投影转为 AF4G64，日志为 `draft_projection=af4g64`。两个内核的快照目录按配置隔离。

```sh
cargo build --workspace --release --locked
BQ=./target/release/bqengine
MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
DRAFT=/path/to/Qwen4-35B-A3B-Dflash2

"$BQ" tokenize --model "$MODEL" --chat --prompt '1+1等于几？只输出数字。'
"$BQ" run --model "$MODEL" --draft "$DRAFT" --activations bf16 --kv-format bf16 --verify-rows auto \
  --prompt '1+1等于几？只输出数字。' --max-tokens 32 --max-memory-mib 27648

# 同一进程内依次执行两个独立请求；再次运行整条命令测试跨进程 SSD 恢复。
"$BQ" run --model "$MODEL" --draft "$DRAFT" --activations bf16 --kv-format bf16 --raw --max-tokens 64 \
  --prompt 'The capital of France is' --prompt 'The capital of France is' \
  --prefix-mib 384 --ssd-dir ./target/prefix-cache --ssd-mib 384 --cache-salt demo
```

- `run` 读取第一分片，其余分片需保留原文件名并放在同一目录。标准路径可以直接映射符合对齐条件的专家权重。分块路径重排量化权重，`mapped_expert_bytes=0`，常驻权重计入 Metal 分配。运行期间不要改写或截断模型文件。
- 默认使用单轮对话模板。`--raw` 直接续写，`--trace` 输出 token ID 和 logit。`--temperature 0` 为贪心。正温度配合 `--seed` 在完整词表上采样。标准路径按累积概率采样，分块路径按位置和词元生成指数噪声，草稿排序共享部分噪声。同深度候选使用相同位置。切换内核、精度或采样方法可能改变输出。
- 默认 `--draft auto` 查找模型旁的 `draft/`，或 `target/*.gguf` 同级的 `../draft/`。没有草稿目录时仅运行主模型；也可指定 `--draft off`。显式目录需含匹配的 `config.json` 和 BF16 `model.safetensors`。确认启动日志为 `draft=dflash2-bf16`，再比较 `--verify-rows auto` 和 `all`。
- `all` 每轮最多验证 8 行。`auto` 可按置信度缩短候选树。分块路径合并历史后缀和神经草稿候选。贪心模式下，最近 8192 个 token 内含锚点的 13 个 token 匹配，且最近两次匹配的后续 14 个 token 完全一致时，还可验证 15 行线性候选。`wide_copies` 记录这种复制的次数。分块路径先验证 8 行，只有跨段预测命中且未停止才验证余下 7 行，每次实际验证计入 `cycles`。标准路径一次处理 15 行，`delta_replays` 记录早拒绝后重算循环状态的次数。
- 输入（含模板）与 `--max-tokens` 之和不得超过 `--max-context`，默认 8192，当前最多 132096。KV 默认 BF16，可用 `--kv-format fp32`。投影输入默认 FP32，`--activations bf16` 将传入稠密和专家矩阵的激活存为 BF16。累加、残差流和循环状态保持 FP32。分块内核用 BF16 保存索引查询值，按 FP32 累加分数。切换激活精度可能改变输出，前缀缓存按精度隔离。`--max-memory-mib` 限制 Metal 分配，包含映射成 Metal 缓冲区的专家权重和页对齐开销。主机前缀缓存、其余文件页和进程开销另计。PLE 默认保留 65536 行，数据约 32 MiB。
- RAM 前缀缓存和 SSD 缓存默认关闭，可独立启用。按模型、配置、`--cache-salt` 隔离，只复用完全相同的提示前缀，不保存生成结果。`--cache-step` 可另存中间检查点。SSD 目录包含提示 token 和模型状态，未加密，请使用私有目录；配额按每个命名空间的逻辑大小计算。看 `cache`、`cached_tokens` 和 `invalid_cache` 判断是否命中。分块路径完整命中无需重算。延长提示时为保持数值一致，会重算不超过 64 行的短前缀或较长前缀末尾未满 16 行的部分。`prefill_replayed_tokens` 累计本次请求重算的行数，包含中间检查点。
- `lookup_ms` 含磁盘读取和校验，`restore_ms` 含 KV 扩容和状态导入，`store_ms` 记录首 token 前导出快照和同步保存的时间。追加时 `shared_kv_bytes` 和 `ssd_prefix_bytes` 是复用的完整页逻辑字节数。
- Qwen4 CLI 将最后一份 SSD 快照的写入与解码重叠。工作线程只使用已导出的 CPU 数据，沿用校验、文件同步和原子替换。返回 `done` 前等待写入完成并检查错误。`write_behind_ms` 记录后台写入时间，`write_wait_ms` 记录收尾等待，后者已包含在总耗时内。Rust 的 `Session::begin` 保持同步，流式调用方可配对使用 `begin_streaming` 和 `finish_cache_write`。

## 单算子基准

```sh
"$BQ" inspect "$MODEL"

# 按 inspect 的输出替换张量名；二维矩阵不传 --expert。
"$BQ" bench --model "$MODEL" --tensor 'blk.3.attn_q.weight'

# 三维张量 [列数, 行数, 专家数] 必须选一个专家，编号从 0 开始。
"$BQ" bench --model "$MODEL" --tensor 'blk.0.ffn_up_exps.weight' --expert 0
```

- 使用小端 GGUF v3。`inspect` 和 `bench` 直接指定包含目标张量的分片。文件通过只读 mmap 打开，运行期间不要改写或截断它。
- `inspect` 列出已识别的二维、三维矩阵类型：F32、F16、BF16、Q2_0、Q4_0、Q8_0、Q4_K、Q5_K、Q6_K、IQ1_S、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ4_NL、IQ4_XS、NVFP4。以张量目录中的实际类型为准。
- 只将选中的量化矩阵和输入复制到共享 Metal 缓冲区，内核边解量化边做点积，不生成完整浮点权重副本。

## 如何看结果

`bench` 交替执行 Rust 标量参考实现（FP64 累加）和 Metal 内核（FP32 累加）。每轮逐行校验，非有限值或绝对误差大于 `1e-4 + 1e-4 × |参考值|` 时退出并报告出错行。

默认预热 3 次，再测 10 次，可用 `--warmup` 和 `--runs` 增加次数。输出中位数、P95、样本标准差和最大绝对误差。Metal 时间包含命令编码、提交、等待和结果读回，不包含编译、首次上传或数值校验。

这些是单算子耗时，不能换算成整模型的 Token/s，也不是与 Splash 的性能对照。

## 生成回归和独立对照

以下 Python 3 脚本只用于测试，不参与原生推理。先构建 Release，设置上文的 `MODEL` 和 `DRAFT`。下例使用 Qwen4，Inkling 的复现方法见上方小模型小节。

```sh
# 关闭草稿为参考；检查 auto / all 每个 ID、五位小数 logit、拒绝和缓存复用。
python3 -B benchmarks/verify.py --model "$MODEL" --draft "$DRAFT" --generate 64 --activations bf16

# 中文固定种子。可追加 --reference-bin <旧二进制>，用支持相同 CLI 参数的构建作主模型参考。
python3 -B benchmarks/verify.py --model "$MODEL" --draft "$DRAFT" --case zh \
  --tokens 157 --generate 48 --temperature 0.65 --seed 71 --activations bf16

# 在不同的位置拆分预填和 KV 页，对照关闭缓存和草稿时的输出。
python3 -B benchmarks/verify.py --model "$MODEL" --draft "$DRAFT" --tokens 3070 \
  --generate 64 --cache-step 1023 --cache-mib 1024 --activations bf16

# 检查重复文本、变化编号、后续分歧和回滚，以及 all 不启用长复制。
python3 -B benchmarks/verify.py --model "$MODEL" --draft "$DRAFT" --history --generate 96 --activations bf16

# 在同一条长提示上分别冷启动主模型、auto 和 all，禁用前缀快照。
python3 -B benchmarks/verify.py --model "$MODEL" --draft "$DRAFT" --single \
  --case en --tokens 32768 --context 33792 --generate 256 --memory 27648 --activations bf16

# 长提示缓存检查：冷、RAM、重启 SSD、追加 5 token、扩展 RAM、再次重启。
python3 -B benchmarks/verify.py --model "$MODEL" --draft "$DRAFT" --cache-only \
  --tokens 8192 --context 9216 --generate 64 --cache-mib 384 --memory 27648 --activations bf16

# 在脚本自己的临时目录内损坏最后一个 KV 页，验证较短前缀回退、修复和再次重启。
python3 -B benchmarks/verify.py --model "$MODEL" --draft "$DRAFT" --cache-only \
  --tokens 3070 --generate 64 --cache-mib 384 --memory 27648 --activations bf16 --check-corruption

# 另需本机 Splash 1.9.3；在回环地址启动离线服务。--out 要使用新文件名。
python3 -B benchmarks/compare.py --model "$MODEL" --draft "$DRAFT" \
  --rows auto --cache cold --case code --tokens 512 --generate 64 \
  --context 8192 --memory 27648 --activations bf16 --record-text --out target/paired-code-512.jsonl

# 同一组单轮对话 token，按已知答案检查 12 道小题。
python3 -B benchmarks/quality.py --model "$MODEL" --draft "$DRAFT" --rows all \
  --out target/quality-all.json

# 将编程题上限提高到 256，额外对照关闭草稿的 BQEngine 逐 token 输出。
python3 -B benchmarks/quality.py --model "$MODEL" --draft "$DRAFT" --rows all \
  --group code --generate 256 --check-target --out target/quality-code-256.json
```

`verify.py` 和 CLI 默认使用 FP32 投影输入。回归日志里的 `trace_sha256` 对每步的 ID 和五位小数 logit 求摘要，包含命中的停止符。加 `--cache-only` 时仅检查冷、热、重启和追加之间的一致性。`--check-corruption` 需要 SSD 配额能同时容纳原提示和扩展两份快照。

`compare.py` 和 `quality.py` 默认让两端都使用 BF16 激活、BF16 KV、FP32 循环状态和 DFlash2。权重通过本地文件指定。正式报告包含 GGUF 各分片、草稿文件和配置的 SHA-256，计算摘要的时间放在请求计时之外。若要复现早期 FP32 对照，用 `--activations fp32` 切换 BQEngine，Splash 仍为 BF16。

缓存测试默认重复完整提示，两个引擎实际复用的前缀长度可能不同。给 `compare.py` 加 `--cache hot --tokens 512 --cache-prefix-tokens 480` 可强制两端复用相同的 480 个位置。脚本先用共享前缀和一个不同的后续 ID 建立快照，再提交原始 512 个 ID。两边的实际命中量必须恰好等于指定值。SSD 续写也支持这一选项。

`compare.py` 交替执行 3 轮预热和 10 轮测量。加 `--smoke` 只跑 1 对诊断，跳过大文件摘要。`--record-text` 额外保存内置提示的生成文本。BQEngine 走本地管道，Splash 走回环 SSE。结果保留每轮确认输出数、延迟、吞吐、缓存命中和内存口径，并列中位数、P95 和样本标准差。缓存命中时不计算两端预填速度比。单项中位数达标或输出摘要一致都不能代替完整的性能与质量验收。

`quality.py` 使用中文、英文、代码和数学的定向小样本，去掉回答首尾空白后逐字比对。截断计为失败。用 `--group` 复测原题的单个类别。加 `--check-target` 会再启动关闭草稿的 BQEngine，对照确认输出的每个 ID 及文本。Inkling 的两端均在模板后加入相同的正文起始标记，按原始完成文本去掉末尾消息结束符再判分。该检查不执行生成的代码，也不评价开放式续写的整体质量。

[Inkling 移植后实测](docs/task.md#inkling-2-mini-直接采用-splash-内核)和 [Qwen4 移植后实测](docs/task.md#qwen4-直接采用-splash-内核)可离线复核，无需模型或 GPU。脚本检查分片清单、轮次、缓存来源、确认输出数、提议和接受数、文本摘要（若保存了文本）及吞吐公式，重新计算各场景统计值和标准答案得分。`--same-build` 要求同一批报告使用相同的二进制、机器、模型文件和精度。

`client_ms_per_cycle` 的计算方法是先将每条正式请求从收到首 token 到结束的时间除以该引擎报告的验证周期数，再取中位数。该值包括客户端传输及收尾时间。两个引擎的周期计数边界可能不同。

BQEngine 的 `cycles` 统计验证草稿或历史候选的批次。当只剩一个输出位置时，主模型可以单独计算最后一个 token。`target_passes` 统计解码阶段全部主模型调用，包含这种收尾，不包含预填充和单独的循环状态回放。新版报告另列 `client_ms_per_target_pass`，用同一段客户端时间除以 `target_passes`。关闭草稿时 `cycles=0`，`target_passes` 仍会记录逐个 token 的主模型调用。

要单独比较主模型验证，可以查看 [Qwen4](docs/qwen4-splash.md#固定-8-行候选树)和 [Inkling](benchmarks/results/2026-12-29/inkling-iq1-s-splash-tiles/diagnostics/README.md#固定候选树后测主模型)的 GPU 计时。用 Splash 记录的 12 棵树固定候选、父节点和已提交的历史，分别统计草稿和主模型的 GPU 时间。`fixed_rows.py` 会离线核对输入、保留路径、真实预测摘要和每轮的测量值。实际生成速度使用上面的独立请求测试。

`seed_sweep.py` 用已记录文本的冷请求采样报告作输入，保留机器、构建、权重、提示和采样参数，依次替换为种子 1 到 16，每次交换两端的启动顺序。每个种子只测一对，用于观察结果对种子的敏感性。正式对照仍按同一种子重复测量。

英文长提示提供两种前文。`--case en` 循环使用编号句子，`--case en-notes` 按编号生成不同的树种、地点和测量记录。两种输入保留相同的末尾问题。可用同一组长度、精度和采样参数分别运行 `compare.py` 和 `verify.py --single`，检查重复内容对生成速度的影响。

`--baseline-dir` 按同名 JSONL 比较两个构建。除二进制摘要和开始时间外，配置和输入 ID 必须一致，BQEngine 的缓存来源和复用量也必须相同。报告同时显示新旧 BQEngine 的解码、每轮耗时和总耗时变化，以及逐轮文本和验证计数相同的次数。加 `--same-build` 可分别检查新旧两批构建的一致性。

```sh
BASE=benchmarks/results/2026-12-29/inkling-iq1-s-optimized
RESULTS=benchmarks/results/2026-12-29/inkling-iq1-s-splash-tiles
python3 -B benchmarks/report.py --same-build --baseline-dir "$BASE" "$RESULTS"/*.jsonl
python3 -B benchmarks/report.py --same-build "$RESULTS"/*.jsonl "$RESULTS"/quality-*.json
# Inkling 的补充实验。
python3 -B benchmarks/draft_gain.py "$RESULTS/code-512-auto-cold.jsonl" \
  --check "$RESULTS/diagnostics/draft-gain.json"
python3 -B benchmarks/fixed_rows.py "$RESULTS/diagnostics/fixed-rows.json"
python3 -B benchmarks/report.py --baseline-dir "$RESULTS/diagnostics/prefill-before" \
  "$RESULTS/code-8192-all-cold.jsonl"

# 本机保留原始报告时，按同一版本核对 Qwen4 和它的补充实验。
RESULTS=benchmarks/results/2026-12-29/qwen4-xl-splash-tiles
python3 -B benchmarks/report.py --same-build "$RESULTS"/*.jsonl "$RESULTS"/quality-*.json \
  "$RESULTS/diagnostics/matched-480.jsonl" "$RESULTS/diagnostics/matched-8160.jsonl" \
  "$RESULTS/diagnostics/en-notes-32768-auto-cold.jsonl"
python3 -B benchmarks/report.py --same-build --baseline-dir "$RESULTS/pre-index" "$RESULTS"/*.jsonl
python3 -B benchmarks/report.py --same-build --baseline-dir "$RESULTS/before" "$RESULTS"/*.jsonl
python3 -B benchmarks/fixed_rows.py "$RESULTS/diagnostics/fixed-8.json"
python3 -B benchmarks/draft_gain.py "$RESULTS/code-512-auto-cold.jsonl" \
  --check "$RESULTS/diagnostics/draft-gain.json"
python3 -B benchmarks/draft_gain.py "$RESULTS/zh-512-auto-cold-sampled.jsonl" \
  --check "$RESULTS/diagnostics/draft-gain-zh.json"
python3 -B benchmarks/seed_sweep.py "$RESULTS/zh-512-auto-cold-sampled.jsonl" \
  --check "$RESULTS/diagnostics/sampling-1-16.jsonl"
```

Darwin 进程物理占用统计可能没有计入文件映射的专家页。请同时看 `mapped_expert_bytes` 和 `engine_peak_bytes`，两者有重叠。不能把进程占用数单独当作引擎所需的全部内存。
