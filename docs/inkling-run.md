# Inkling-2-Mini UD-IQ1_S

新版 `Engine` 与 Splash 1.9.3 的单请求、四路并发数据及运行命令见 [Inkling 实测](inkling-v1.md)。下方的 `--inkling-kernels` 参数供 `bqengine run` 单流路径使用。

此路径针对 Unsloth 的 `inkling2_loop` 文本权重和 [incoai BF16 DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)。[主模型](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1)与草稿文件合计约 8.75 GB。无需视觉投影器或 DSpark。其他量化和旧的 `inkling2` 布局未验证。

分块路径直接移植了 [Splash 1.9.3 的 Metal 实现](../kernels/inkling/splash/README.md)。运行 BQEngine 只需本地模型和系统 Metal。分块实现沿用上游 [Apache 2.0 许可](../kernels/inkling/splash/LICENSE)和 [ggml 声明](../kernels/inkling/splash/THIRD_PARTY_NOTICES)。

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
- 参见[移植后的实测](task.md#inkling-2-mini-直接采用-splash-内核)、[上一版优化](task.md#inkling-2-mini-单轮优化)和[最初对照](task.md#inkling-2-mini-性能对照)。每轮时间包括草稿、验证和收尾。比较每秒输出量时也要看生成内容和验证轮数。
