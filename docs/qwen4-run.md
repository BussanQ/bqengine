# Qwen4 本地生成与缓存

Qwen4-35B-A3B UD-Q4_K_XL 已接入 [Splash 1.9.3 的 Metal 分块实现](../kernels/qwen4/splash/README.md)。和 Inkling 共享 GGUF 投影与候选选择，使用独立的循环状态、稀疏注意力和专家内核。[原单流路径记录](qwen4-splash.md)同时给出实际请求和固定候选树的结果。新版 `Engine` 的测试命令见[本机复现](qwen4-v1.md#本机复现)。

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
