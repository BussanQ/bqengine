# 自检、单算子基准与对照测试

## 比较两个版本的批处理引擎

`compare_v1.py` 的 `--baseline-host` 接受另一个版本的 `bench_ids` 可执行文件。两个宿主分时使用同一设备，读取完全相同的输入 ID 和缓存盐。脚本分别统计全文相同和所有确认 ID 相同的请求对数。构建方法、各模型参数及复核命令见 [Rust 迁移与同机对照](rust-port-v1.md)。省略该参数时仍与 Splash 1.9.3 对照。

用 `report_v1.py` 复核时，指定 `--require-fixed-parity` 可逐对检查两版宿主的固定验证结果，包括确认 ID、文本、缓存用量、验证轮数、提议数和接受数。指定 `--min-rate-ratio 1` 则要求每个场景的速度中位数至少等于对照端。单路采用解码速度，多路采用整批吞吐。任意一项未通过，脚本会列出差异并返回非零退出码。每次传入同一个模型的结果文件。

```sh
python3 -B benchmarks/report_v1.py --require-fixed-parity --min-rate-ratio 1 \
  "$OUT/qwen4/all-1.jsonl" "$OUT/qwen4/auto-1.jsonl" "$OUT/qwen4/auto-4.jsonl"
```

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

以下 Python 3 脚本只用于测试，不参与原生推理。先构建 Release，设置上文的 `MODEL` 和 `DRAFT`。下例使用 Qwen4，Inkling 的复现方法见 [Inkling-2-Mini UD-IQ1_S](inkling-run.md)。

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

[Inkling 移植后实测](task.md#inkling-2-mini-直接采用-splash-内核)和 [Qwen4 移植后实测](task.md#qwen4-直接采用-splash-内核)可离线复核，无需模型或 GPU。脚本检查分片清单、轮次、缓存来源、确认输出数、提议和接受数、文本摘要（若保存了文本）及吞吐公式，重新计算各场景统计值和标准答案得分。`--same-build` 要求同一批报告使用相同的二进制、机器、模型文件和精度。

`client_ms_per_cycle` 的计算方法是先将每条正式请求从收到首 token 到结束的时间除以该引擎报告的验证周期数，再取中位数。该值包括客户端传输及收尾时间。两个引擎的周期计数边界可能不同。

BQEngine 的 `cycles` 统计验证草稿或历史候选的批次。当只剩一个输出位置时，主模型可以单独计算最后一个 token。`target_passes` 统计解码阶段全部主模型调用，包含这种收尾，不包含预填充和单独的循环状态回放。新版报告另列 `client_ms_per_target_pass`，用同一段客户端时间除以 `target_passes`。关闭草稿时 `cycles=0`，`target_passes` 仍会记录逐个 token 的主模型调用。

要单独比较主模型验证，可以查看 [Qwen4](qwen4-splash.md#固定-8-行候选树)和 [Inkling](../benchmarks/results/2026-12-29/inkling-iq1-s-splash-tiles/diagnostics/README.md#固定候选树后测主模型)的 GPU 计时。用 Splash 记录的 12 棵树固定候选、父节点和已提交的历史，分别统计草稿和主模型的 GPU 时间。`fixed_rows.py` 会离线核对输入、保留路径、真实预测摘要和每轮的测量值。实际生成速度使用上面的独立请求测试。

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
