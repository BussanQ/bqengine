# BQEngine

BQEngine 专注于 Apple Silicon 上的 Rust + Metal 底层推理。V1.0 规划交付可独立集成的 Rust 推理库，保留 CLI 用于本地推理、诊断和基准测试。界面、网络服务、安装和更新由宿主程序负责。

**当前是实验版本，未通过 V0.4 单请求和 V0.5 长上下文性能验收。** 已支持本地 GGUF 文本生成、DFlash2 推测解码与多级前缀缓存。已测 Qwen4 `UD-Q4_K_XL` 和 Inkling-2-Mini `UD-IQ1_S`，两者各配自己的 BF16 DFlash2。其他模型、量化和 MLX 路径需单独验证。见[技术方案](docs/BQEngine-技术方案-v1.0.md)与[开发记录和实测数据](docs/task.md)。

## 无模型自检

使用 Apple Silicon Mac、可用的 Metal 设备和稳定版 Rust/Cargo。首次构建需要获取 Cargo 依赖。内核源码嵌入二进制，由系统 Metal 运行时编译，不调用 `xcrun metal`，也不会下载模型。

```sh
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

```sh
cargo build --workspace --release --locked
BQ=./target/release/bqengine
MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
DRAFT=/path/to/Qwen4-35B-A3B-Dflash2

"$BQ" tokenize --model "$MODEL" --chat --prompt '1+1等于几？只输出数字。'
"$BQ" run --model "$MODEL" --draft "$DRAFT" --verify-rows auto \
  --prompt '1+1等于几？只输出数字。' --max-tokens 32 --max-memory-mib 27648

# 同一进程内依次执行两个独立请求；再次运行整条命令测试跨进程 SSD 恢复。
"$BQ" run --model "$MODEL" --draft "$DRAFT" --raw --max-tokens 64 \
  --prompt 'The capital of France is' --prompt 'The capital of France is' \
  --prefix-mib 384 --ssd-dir ./target/prefix-cache --ssd-mib 384 --cache-salt demo
```

- `run` 读取第一分片，其余分片需保留原文件名并放在同一目录。符合对齐条件的专家权重直接绑定 GGUF 只读映射，不能在运行期间改写或截断权重文件。加载日志中的 `mapped_expert_bytes` 是直接绑定的权重字节数。默认使用单轮对话模板；`--raw` 直接续写，`--trace` 输出 token ID 和 logit。`--temperature 0` 为贪心。正温度配合 `--seed` 在完整词表上采样。Metal 按 256 个词元分块汇总概率并定位累积分布区间，极小的次正规温度或落在边界附近的抽样回到 CPU 双精度累加。随机数按确认位置取得，同深度的候选共用一个随机数。
- 默认 `--draft auto` 查找模型旁的 `draft/`，或 `target/*.gguf` 同级的 `../draft/`。没有草稿目录时仅运行主模型；也可指定 `--draft off`。显式目录需含匹配的 `config.json` 和 BF16 `model.safetensors`。确认启动日志为 `draft=dflash2-bf16`，再比较 `--verify-rows auto` 和 `all`。
- `all` 每轮最多验证 8 行草稿。`auto` 根据置信度缩短草稿树，也可从已确认的最近 8192 个 token 里复制候选。贪心模式下，含锚点的 13 个 token 匹配、且最近两次匹配的后续 14 个 token 完全一致时，可验证 15 行线性候选。所有候选都由主模型验证。`wide_copies` 记录这种批次的次数，`delta_replays` 记录早拒绝后重算循环状态的次数。
- 输入（含模板）与 `--max-tokens` 之和不得超过 `--max-context`，默认 8192，当前最多 132096。KV 默认 BF16，可用 `--kv-format fp32`。投影输入默认 FP32，`--activations bf16` 将传入稠密和专家矩阵的激活存为 BF16。累加、残差流、循环状态和稀疏索引查询保持 FP32。切换激活精度可能改变输出，前缀缓存按精度隔离。`--max-memory-mib` 限制 Metal 分配，包含映射成 Metal 缓冲区的专家权重和页对齐开销。主机前缀缓存、其余文件页和进程开销另计。PLE 默认保留 65536 行，数据约 32 MiB。
- RAM 前缀缓存和 SSD 缓存默认关闭，可独立启用。按模型、配置、`--cache-salt` 隔离，只复用完全相同的提示前缀，不保存生成结果。`--cache-step` 可另存中间检查点。SSD 目录包含提示 token 和模型状态，未加密，请使用私有目录；配额按每个命名空间的逻辑大小计算。看 `cache`、`cached_tokens` 和 `invalid_cache` 判断是否命中。
- `lookup_ms` 含磁盘读取和校验，`restore_ms` 含 KV 扩容和状态导入，`store_ms` 累计本请求各检查点的导出和保存时间。这些时间已包含在首 token 延迟中。追加时 `shared_kv_bytes` 和 `ssd_prefix_bytes` 是复用的完整页逻辑字节数。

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

`compare.py` 交替执行 3 轮预热和 10 轮测量。加 `--smoke` 只跑 1 对诊断，跳过大文件摘要。`--record-text` 额外保存内置提示的生成文本。BQEngine 走本地管道，Splash 走回环 SSE。结果保留每轮确认输出数、延迟、吞吐、缓存命中和内存口径，并列中位数、P95 和样本标准差。缓存命中时不计算两端预填速度比。单项中位数达标或输出摘要一致都不能代替完整的性能与质量验收。

`quality.py` 使用中文、英文、代码和数学的定向小样本，去掉回答首尾空白后逐字比对。截断计为失败。用 `--group` 复测原题的单个类别。加 `--check-target` 会再启动关闭草稿的 BQEngine，对照确认输出的每个 ID 及文本。Inkling 的两端均在模板后加入相同的正文起始标记，按原始完成文本去掉末尾消息结束符再判分。该检查不执行生成的代码，也不评价开放式续写的整体质量。

[Inkling 移植后实测](docs/task.md#inkling-2-mini-直接采用-splash-内核)和 [Qwen4 实测记录](docs/task.md#单请求对照记录)可离线复核，无需模型或 GPU。脚本检查分片清单、轮次、缓存来源、确认输出数、提议和接受数、文本摘要（若保存了文本）及吞吐公式，重新计算各场景统计值和标准答案得分。`--same-build` 要求同一批报告使用相同的二进制、机器、模型文件和精度。

`client_ms_per_cycle` 的计算方法是先将每条正式请求从收到首 token 到结束的时间除以该引擎报告的验证周期数，再取中位数。该值包括客户端传输及收尾时间。两个引擎的周期计数边界可能不同。

要单独比较主模型验证，可以查看[固定 8 行候选的 GPU 计时](benchmarks/results/2026-12-29/inkling-iq1-s-splash-tiles/diagnostics/README.md#固定候选树后测主模型)。用 Splash 记录的 12 棵树固定候选、父节点和已提交的历史，分别统计草稿和主模型的 GPU 时间。`fixed_rows.py` 会离线核对输入、保留路径、真实预测摘要和每轮的测量值。实际生成速度使用上面的独立请求测试。

`--baseline-dir` 按同名 JSONL 比较两个构建。除二进制摘要和开始时间外，配置和输入 ID 必须一致，BQEngine 的缓存来源和复用量也必须相同。报告同时显示新旧 BQEngine 的解码、每轮耗时和总耗时变化，以及逐轮文本和验证计数相同的次数。加 `--same-build` 可分别检查新旧两批构建的一致性。

```sh
BASE=benchmarks/results/2026-12-29/inkling-iq1-s-optimized
RESULTS=benchmarks/results/2026-12-29/inkling-iq1-s-splash-tiles
python3 -B benchmarks/report.py --same-build --baseline-dir "$BASE" "$RESULTS"/*.jsonl
# 复核 Qwen4 时改用 RESULTS=benchmarks/results/2026-12-29/final
python3 -B benchmarks/report.py --same-build "$RESULTS"/*.jsonl "$RESULTS"/quality-*.json
# 仅 Inkling 的补充实验，离线验证分开进行。
python3 -B benchmarks/draft_gain.py "$RESULTS/code-512-auto-cold.jsonl" \
  --check "$RESULTS/diagnostics/draft-gain.json"
python3 -B benchmarks/fixed_rows.py "$RESULTS/diagnostics/fixed-rows.json"
python3 -B benchmarks/report.py --baseline-dir "$RESULTS/diagnostics/prefill-before" \
  "$RESULTS/code-8192-all-cold.jsonl"
```

Darwin 进程物理占用统计可能没有计入文件映射的专家页。请同时看 `mapped_expert_bytes` 和 `engine_peak_bytes`，两者有重叠。不能把进程占用数单独当作引擎所需的全部内存。
