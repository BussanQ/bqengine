# Qwen4-35B-A3B 与 Splash 1.9.3 的对照

**固定相同的 8 行候选树后，BQEngine 的主模型 GPU 验证时间从 45.96 降到 26.79 ms/轮，缩短 41.7%。Splash 是 26.61 ms/轮。** 代码提示 512 个输入、64 个输出时，`all` 解码从 81.57 升至 156.68 tok/s，Splash 为 155.53 tok/s。`auto` 从 83.93 升至 143.91 tok/s，仍低于 Splash 的 149.71 tok/s。

实际生成还受到主模型调用次数和草稿接受情况的影响。两种模式在上述短代码冷请求中均有 10/10 对全文一致。长输出和中文采样存在差异，速度不能直接外推到其他提示。当前仍未满足 V0.4 和 V0.5 的全部验收条件。

测试使用同一台 Apple M4 Pro，64 GiB 统一内存，macOS 27.2.1。主模型为本机已有的 Unsloth `Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` 双分片，草稿为本地 RadixArk 目录里的 BF16 DFlash2。两端直接使用同一组文件。主模型不重新量化。BQEngine 和 Splash 都按各自的加载实现处理 BF16 草稿，BQEngine 分块内核将其投影权重转成 AF4G64。详见[上游源码对应关系和使用条件](../kernels/qwen4/splash/README.md)。

下文的“优化前”指已有 Inkling 分块支持、Qwen4 仍走原路径的构建。实验依次接入矩阵与专家分块、循环验证与草稿优化，再优化长上下文索引、注意力和草稿驻留。正文主表和生成回归都使用最后一次构建。历史版本仅用于分项对照。

## 单请求实测

除明确标注的新旧版本外，斜杠左右均为 **BQEngine / Splash**。每个场景单独跑 3 对预热与 10 对测量。每对先启动 BQEngine，再启动原版 Splash，两个模型进程不同时常驻。独立短提示预热后再测目标输入，加载模型和编译时间不计入请求。冷请求表示未命中被测前缀。热请求先在同一进程建立该前缀。SSD 场景先写入再重启引擎。首 token 和总耗时均按客户端计时，BQEngine 经本机管道传递确认 ID，Splash 经回环 SSE 返回文本。解码速度按首 token 之后的确认输出数除以后续时间计算。

两端均为单并发，使用相同的输入 ID、输出上限、采样参数、BF16 激活、BF16 KV、FP32 状态、原始权重及 DFlash2。除中文采样温度 0.65、种子 71 外，均为贪心、种子 42。512、8192、32768、131072 输入分别使用 8192、9216、33792、132096 上下文。128K 预算 32768 MiB，其余 27648 MiB。RAM 热请求为 BQEngine 设置 1024 MiB 前缀缓存，Splash 在自身内存预算内管理缓存。SSD 测试为两端设置 1024 MiB 磁盘上限。表内为中位数，百分比基于未舍入的数值。耗时的负号表示 BQEngine 用时更少。

| 场景及原始数据 | 首 token ms | 解码 tok/s | 解码相对 Splash | 总耗时 ms | 总耗时相对 Splash |
|---|---:|---:|---:|---:|---:|
| [代码 512 → 64 冷 auto](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/code-512-auto-cold.jsonl) | 601.65 / 604.58 | 143.91 / 149.71 | -3.9% | 1039.50 / 1025.45 | +1.4% |
| [代码 512 → 64 冷 all](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/code-512-all-cold.jsonl) | 601.66 / 604.70 | 156.68 / 155.53 | +0.7% | 1003.20 / 1010.12 | -0.7% |
| [代码 512 → 256 冷 auto](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/code-512-auto-cold-256.jsonl) | 614.23 / 621.54 | 160.11 / 172.18 | -7.0% | 2210.64 / 2100.68 | +5.2% |
| [中文采样 512 → 64 冷 auto](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/zh-512-auto-cold-sampled.jsonl) | 591.73 / 595.20 | 62.65 / 86.17 | -27.3% | 1597.56 / 1326.28 | +20.5% |
| [代码 512 → 64 RAM all](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/code-512-all-hot.jsonl) | 4.49 / 82.73 | 158.14 / 166.72 | -5.1% | 403.21 / 460.68 | -12.5% |
| [代码 8192 → 64 冷 all](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/code-8192-all-cold.jsonl) | 9297.60 / 9291.88 | 145.83 / 157.86 | -7.6% | 9729.86 / 9688.03 | +0.4% |
| [代码 8192 → 64 SSD all](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/code-8192-all-ssd.jsonl) | 36.87 / 135.49 | 146.10 / 146.42 | -0.2% | 469.18 / 566.20 | -17.1% |
| [英文 32768 → 256 冷 auto](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/en-32768-auto-cold.jsonl) | 38251.15 / 38187.04 | 212.31 / 160.81 | +32.0% | 39454.29 / 39772.27 | -0.8% |
| [数学 131072 → 64 冷 all](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/math-131072-all-cold.jsonl) | 159625.54 / 158368.64 | 137.88 / 129.58 | +6.4% | 160081.92 / 158855.87 | +0.8% |

- **512 代码冷请求** 使用 `all` 时，解码和总耗时都与 Splash 相差不到 1%。改为 `auto` 或生成 256 个 token 时，BQEngine 解码仍分别低 3.9% 和 7.0%。
- **128K 数学冷请求** 的两端全文一致，BQEngine 在 10 对中有 8 对解码更快。首 token 多用约 1.26 秒，最终总耗时仍多 1.23 秒。32K 英文的生成包含较多重复片段，见下方更换前文的独立对照。
- **重复完整提示** 时，BQEngine 能直接返回已保存的首个预测，比 Splash 多复用 32 个位置。限制两端复用相同长度并追加相同内容后，BQEngine 的首 token 在 RAM 和 SSD 两组中均较慢。

### 与优化前的同机重测比较

下表中成对的数字按 **优化前 / 移植后** 排列。两次测试的计时方法、权重、输入、预算和预热 ID 一致。对照脚本只允许配置中的开始时间和构建摘要不同。不同输出的场景同时受内容影响。

| 场景及旧版原始数据 | 首 token ms | 客户端 ms/轮 | 每轮用时变化 | 解码 tok/s | 解码变化 | 总耗时变化 | 新旧全文相同 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [代码 512 → 64 冷 auto](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/before/code-512-auto-cold.jsonl) | 820.83 / 601.65 | 50.04 / 29.18 | -41.7% | 83.93 / 143.91 | +71.5% | -33.9% | 10/10 |
| [代码 512 → 64 冷 all](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/before/code-512-all-cold.jsonl) | 829.51 / 601.66 | 55.17 / 30.93 | -43.9% | 81.57 / 156.68 | +92.1% | -37.4% | 10/10 |
| [代码 512 → 256 冷 auto](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/before/code-512-auto-cold-256.jsonl) | 821.99 / 614.23 | 50.52 / 28.96 | -42.7% | 103.02 / 160.11 | +55.4% | -33.0% | 0/10 |
| [中文采样 512 → 64 冷 auto](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/before/zh-512-auto-cold-sampled.jsonl) | 807.73 / 591.73 | 44.04 / 28.73 | -34.8% | 42.07 / 62.65 | +48.9% | -30.7% | 0/10 |
| [代码 512 → 64 RAM all](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/before/code-512-all-hot.jsonl) | 4.31 / 4.49 | 55.03 / 30.64 | -44.3% | 81.77 / 158.14 | +93.4% | -48.0% | 10/10 |
| [代码 8192 → 64 冷 all](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/before/code-8192-all-cold.jsonl) | 13169.60 / 9297.60 | 53.49 / 30.86 | -42.3% | 90.60 / 145.83 | +61.0% | -29.8% | 0/10 |
| [代码 8192 → 64 SSD all](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/before/code-8192-all-ssd.jsonl) | 34.14 / 36.87 | 53.20 / 30.80 | -42.1% | 91.09 / 146.10 | +60.4% | -35.4% | 0/10 |
| [英文 32768 → 256 冷 auto](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/before/en-32768-auto-cold.jsonl) | 52852.92 / 38251.15 | 49.61 / 31.61 | -36.3% | 81.59 / 212.31 | +160.2% | -29.5% | 0/10 |
| [数学 131072 → 64 冷 all](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/before/math-131072-all-cold.jsonl) | 217158.75 / 159625.54 | 57.07 / 32.64 | -42.8% | 84.91 / 137.88 | +62.4% | -26.5% | 0/10 |

9 个场景的解码中位数都高于优化前。新旧两版在 512 代码冷请求的两种模式和 512 代码 RAM 请求中输出相同。其余 6 组输出不同，尤其是重复续写的 32K 英文。长提示的首 token 用时可单独衡量输入处理的改善。128K 数学从 217.16 秒降至 159.63 秒，8K 代码从 13.17 秒降至 9.30 秒。

### 验证轮数与调用次数

`cycles` 是引擎自报的推测验证批次。BQEngine 增加了 `target_passes`，包含最后只剩一个输出位置时的独立主模型调用。表中“含收尾”将每个请求首 token 后的时间分别除以 BQEngine 的 `target_passes` 和 Splash 报告的 `cycles`，再取中位数，仍包含草稿、CPU 和传输时间。接受数与提议数各按引擎原有口径。文本一致按同轮完整文本的 SHA-256 判断。不同文本数分别统计两端 10 次输出中去重后的全文数。

| 场景 | 客户端 ms/轮 | 报告轮数 | BQ 主模型次数 | 含收尾 ms/次 | 接受数 | 提议数 | 不同文本数 | 两端全文相同 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 代码 512 → 64 冷 auto | 29.18 / 28.05 | 15 / 15 | 16 | 27.36 / 28.05 | 47 / 49 | 77 / 93.5 | 1 / 1 | 10/10 |
| 代码 512 → 64 冷 all | 30.93 / 28.93 | 13 / 14 | 14 | 28.72 / 28.93 | 49 / 50 | 89 / 91 | 1 / 1 | 10/10 |
| 代码 512 → 256 冷 auto | 28.96 / 29.62 | 55 / 50 | 55 | 28.96 / 29.62 | 200 / 206 | 311 / 349 | 1 / 1 | 0/10 |
| 中文采样 512 → 64 冷 auto | 28.73 / 28.12 | 35 / 26 | 36 | 27.93 / 28.12 | 27 / 37 | 196 / 164 | 1 / 1 | 0/10 |
| 代码 512 → 64 RAM all | 30.64 / 29.07 | 13 / 13 | 14 | 28.45 / 29.07 | 49 / 50 | 89 / 89 | 1 / 1 | 0/10 |
| 代码 8192 → 64 冷 all | 30.86 / 30.70 | 14 / 13 | 14 | 30.86 / 30.70 | 49 / 51 | 94 / 90 | 1 / 1 | 0/10 |
| 代码 8192 → 64 SSD all | 30.80 / 30.73 | 14 / 14 | 14 | 30.80 / 30.73 | 49 / 50 | 94 / 96 | 1 / 1 | 0/10 |
| 英文 32768 → 256 冷 auto | 31.61 / 33.77 | 38 / 47 | 38 | 31.61 / 33.77 | 225 / 209 | 253 / 382 | 1 / 2 | 0/10 |
| 数学 131072 → 64 冷 all | 32.64 / 32.41 | 14 / 15 | 14 | 32.64 / 32.41 | 49 / 49 | 98 / 100 | 1 / 1 | 10/10 |

- 512 代码冷请求选择 `all` 时，BQEngine 报告 13 批，另有 1 次收尾。Splash 报告 14 轮。解码阶段每次用时为 28.72 / 28.93 ms。按 `cycles` 直接相除会放大单次成本差距。
- `auto` 下两端均报告 15 批，BQEngine 实际调用主模型 16 次。即使每次用时为 27.36 / 28.05 ms，额外一次计算仍使整段解码较慢。把输出上限提升到 256 后，两端调用次数或轮数变为 55 / 50，文本也开始不同。
- 中文采样在种子 71 下尤其明显。BQEngine 用了 36 次主模型计算，Splash 报告 26 轮，每次分别为 27.93 / 28.12 ms。两端在该种子下各自的 10 次输出稳定，但全文互不相同。多种子结果单独列在下方。

### 32K 英文对前文重复程度的敏感性

原英文测试循环使用同一段编号叙述。为检查对结果的影响，把前文替换成各有不同编号、树种、地点和测量值的合成观测记录。两组均为 32768 个输入、末尾相同的 22 个 ID、相同采样设置、`auto` 和 256 个输出。各独立预热 3 对、测量 10 对。

| 32K 英文输入 | 重复的 16 token 片段 | 首 token ms | 解码 tok/s | 总耗时 ms | 次数或轮数 | BQ 长复制 | 重复的 8 词片段 | 两端全文相同 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [重复叙述](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/en-32768-auto-cold.jsonl) | 94.09% | 38251.15 / 38187.04 | 212.31 / 160.81 | 39454.29 / 39772.27 | 38 / 47 | 8 | 84.6% / 67.2% | 0/10 |
| [不同观测记录](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/en-notes-32768-auto-cold.jsonl) | 0.17% | 38727.45 / 38660.37 | 87.31 / 87.25 | 41648.28 / 41584.60 | 101 / 98 | 0 | 0.0% / 0.0% | 0/10 |

重复率按滑动窗口计算。把首次出现以外的窗口数除以窗口总数，允许相邻窗口重叠。输入按 16 个连续 ID，输出按 8 个连续英文词计算，英文词取小写连续字母。输出重复率、验证次数和长复制次数取正式轮次中位数。见[两组的重复与验证统计](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/english.json)。

- 原输入下，BQEngine 在回答中反复复述观测句，最常见的 8 词片段出现了 16 次。Splash 也重复了回答的开头。BQEngine 启用了 8 次长复制。关闭草稿后 BQEngine 仍生成相同的 256 个 ID。
- 更换前文后，两端解码中位数只差 0.06 tok/s，BQEngine 在 5/10 对里更快。两端分别产生 1 份和 3 份不同文本。Splash 其中一次转而列举观测记录，只用了 67 轮，达到 117.25 tok/s，该轮保留在统计内。两端解码速度的样本标准差分别为 0.25 和 9.54 tok/s。
- 这组结果说明原先 32.0% 的优势依赖输入和实际续写。两组回答都存在偏离题意的情况。重复率只描述文本特征，不能用来判断答案是否正确。

## 如何定位单轮差距

### 固定 8 行候选树

普通请求的每轮时间同时受草稿、树宽、专家访问、拒绝位置和输出内容影响。为隔离主模型验证成本，实验从 [Splash 的解码基准](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/dev/benchmarks/decode_profile.mm)采集 512 代码提示、64 个输出、`all` 模式下前 12 棵完整的 8 行树。每棵树保留 8 个输入 ID、父节点和接受路径，合计 96 个候选行，推进 51 个已确认位置。

- 从固定的 Splash 源码构建诊断程序，加载本机 1.9.3 的 `splash.metallib` 和同一份模型文件。树采集和计时分开运行。检查完整 64 个输出的摘要和每轮保留的 ID。计时使用默认专家路径。
- BQEngine 的三个计时构建均运行自己的草稿，然后用录下的候选和父节点执行一次主模型计算。记录每个节点的主模型预测，按录下的接受路径推进历史。所有引擎以同一棵树及同一段历史开始下一轮。这里的 51 个位置由实验固定，不能用来计算自由生成的 tok/s 或接受率。
- 读取 Metal 命令缓冲区的 `GPUStartTime`、`GPUEndTime`。BQEngine 每轮分别记录草稿和主模型命令。Splash 按实际派发顺序归并该轮的草稿命令、验证准备及主模型命令。间隔中 CPU 的工作不计入 GPU 时间。每个构建先对 12 轮取均值，再对 10 次正式测量取中位数，合计用时逐轮相加后独立统计。每次轮换最先运行的引擎，每四次反向轮换。
- 中间版已经接入 GGUF 分块投影、专家分组、稀疏注意力及循环层的分块预填充。它仍按原路径验证循环层，草稿输出计算整个词表。移植后在验证时合并循环层操作，按保留路径延迟更新状态，并按近期 ID 为草稿选择词表范围。

| 构建 | 主模型 ms | 主模型范围 ms | 主模型标准差 ms | 草稿 ms | 合计 ms |
|---|---:|---:|---:|---:|---:|
| BQEngine 优化前 | 45.96 | 45.63–46.11 | 0.145 | 6.43 | 52.40 |
| BQEngine 中间版 | 29.35 | 29.25–29.42 | 0.045 | 3.43 | 32.78 |
| BQEngine 移植后 | 26.79 | 26.63–26.91 | 0.080 | 2.22 | 29.02 |
| Splash 1.9.3 | 26.61 | 26.40–26.73 | 0.104 | 2.22 | 28.83 |

移植后主模型验证用时比优化前缩短 41.7%，比中间版缩短 8.7%，与 Splash 的差值为 +0.18 ms/轮。草稿时间缩短 65.5%。两部分合计从 52.40 降到 29.02 ms/轮，Splash 为 28.83 ms/轮。固定输入下，10 次测量中移植后主模型用时高于 Splash 的有 10 次。

独立的调试程序在这次采集时用了 15 轮，原版服务的正式请求用了 14 轮。沿采集时保留的路径对照下一步预测，移植后 BQEngine 在第 29 个输出位置与调试程序不一致。对照原版服务的自由生成时，512 代码冷请求的两种模式均有 10/10 对全文一致。两种测法分开报告。

[原始树、逐轮时间和预测](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/fixed-8.json)可以用 [fixed_rows.py](../benchmarks/fixed_rows.py) 离线复核。它会校验保留路径、下一轮起点、Qwen4 词表范围和全部预测摘要。

### 相同权重为何仍可能输出不同文本

[Splash 的专家内核](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels/shared/moe_gguf.metal)允许小专家切换按列计算。只在单独的数值诊断中调用 Splash 自带的 `stageExpertTiles`，将专家固定为矩阵分块。两次都使用上述 512 代码提示和相同权重。

1. 在 Splash 内部切换这个选项后，第一层的注意力输入、前馈输入、专家编号和权重仍逐位相同。专家合并后，1,048,576 个值有 119 个不同，涉及 7 个位置。这 7 个位置都路由到了只收到 1 行或 2 行输入的专家。该层残差有 476 个值不同。见[两种计算的原始摘要](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/expert-numeric.json)。
2. 在 BQEngine 的诊断构建与固定专家分块的 Splash 之间，前 39 层的 512 × 8192 个 FP32 残差逐层逐位一致。草稿所读的 5,242,880 个 BF16 特征、初始投影、首轮 7 × 96064 个草稿分数、112 个候选 ID 和相应分数也一致。与默认 Splash 比较时，这 112 个候选中有 82 个 ID 不同。见[逐层对照](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/release-numeric.json)。
3. 最后一个提示位置的输出头输入有 15/2048 个 BF16 值与固定分块版 Splash 不同。诊断构建仅把该位置前馈专家改为连续累加，差异降到 0/2048。见[独立控制实验](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/control-numeric.json)。正式构建保留单行列计算。其他较长提示和树验证中的专家维持与矩阵块一致的累加顺序，避免专家行数变化影响同一路径的结果。

以上记录只覆盖指定提示和首轮草稿。正常性能对照使用 Homebrew 安装的原版 Splash，不开启这个调试选项。BQEngine 的推测解码正确性由同一路径下关闭草稿的主模型单独核对。

### 长提示解码为什么还会变慢

第一版分块内核在 128K 数学样本上有 10/10 对全文相同、两端都接受 49 个候选。BQEngine 实际调用主模型 14 次，Splash 报告 15 轮，但首 token 后每次平均耗时的中位数为 36.87 / 32.62 ms，BQEngine 仍多用 13.0%。以下实验分别检查索引计算和草稿等待。

1. **长上下文的稀疏索引。** 原路径让每行分别扫描已完成的块。本次移植 [Splash 的树索引](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/metal/kernels/shared/block_indexer.metal)，每组 8 行共享历史键，另算各自完成的块，按行选出 512 个完整块。[单层合成实验](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/tree-index.json)在起点 131077、8 行候选下，计算分数的 GPU 中位数从 114.14 降到 65.81 微秒，筛选从 66.23 降到 19.78 微秒。这两项独立计时。试验包括 1、3、6、8 行和不同长度，在 8 组输入上与旧版的分数和索引均相同。
2. **选择单组或分片筛选。** 对最长上下文另试了上游的分片直方图。在[完整 RAM 命中的 128K 诊断](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/index-variants.json)中，先用 SSD 恢复同一份快照，再按单组、分片、分片、单组的顺序各跑一批，每批 9 次。解码中位数分别约 139.4 和 139.6 tok/s，相差 0.15%，各自的样本标准差约 0.54 tok/s。当前配置最多需要对 33024 个块排名，保留单组筛选，省去三次额外派发及分片所需的暂存区。
3. **第一轮草稿的等待。** 128K 预填充持续约 160 秒。期间草稿中有一部分权重很久没有被读取。[两次独立的单请求诊断](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/draft-residency.json)中，生成的 64 个输出对应同一份文本，接受数和调用次数相同。在预填充命令中声明草稿投影和两张筛选表的 Metal 驻留后，第一轮草稿命令的总耗时从 45.86 降至 3.68 ms。扣除 CPU 编码、提交和 GPU 执行后，剩余时间从 43.34 降到 1.21 ms。这个差值包含驱动调度与等待，不能全部归为换页。诊断程序还记录了另一种只保护重排投影的尝试。正式版本仅在预填充命令执行期间请求草稿驻留。

在[同一份已缓存的 128K 提示](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/math-131072-all-cold-index.json)上，先独立验证第一版树索引，包括分片筛选，尚未加入驻留和后续注意力改动。两次按相反顺序运行新旧构建，每次各有 2 次预热和 5 次正式内存命中。每次确认的 64 个 ID、验证量与文本都相同。解码从 134.37 升至 139.19 tok/s。[32K](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/en-32768-auto-cold-index.json)从 209.99 升至 211.79，[8K](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/code-8192-all-cold-index.json)从 146.94 变为 146.90。

下面回到完整的冷请求。每行按 **第一版分块 / 最终版分块** 排列。最终版还调整了解码时的 KV 头调度和注意力线程组。固定输入、预算和解码选项后，前面 9 个场景共 90 对新旧 BQEngine 请求的输出文本、验证批次、提议数和接受数都一致。下表列出其中的三个长提示。

| 冷请求 | 首 token ms | 解码 tok/s | 解码变化 | 总耗时 ms | 新旧全文相同 | 验证计数相同 |
|---|---:|---:|---:|---:|---:|---:|
| [代码 8192 → 64](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/pre-index/code-8192-all-cold.jsonl) | 9308.35 / 9297.60 | 144.45 / 145.83 | +0.9% | 9744.99 / 9729.86 | 10/10 | 10/10 |
| [英文 32768 → 256](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/pre-index/en-32768-auto-cold.jsonl) | 38313.91 / 38251.15 | 209.88 / 212.31 | +1.2% | 39527.29 / 39454.29 | 10/10 | 10/10 |
| [数学 131072 → 64](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/pre-index/math-131072-all-cold.jsonl) | 159880.41 / 159625.54 | 122.04 / 137.88 | +13.0% | 160396.87 / 160081.92 | 10/10 | 10/10 |

## 生成与缓存回归

### 与关闭草稿的主模型核对

以下各项以相同内核下关闭草稿的 BQEngine 为参考，逐个核对确认 ID 和保留五位小数的 logit。`auto` 与 `all` 各通过 1920 个位置。重复请求和缓存恢复也计入位置数。这个计数只衡量 BQEngine 内部一致性。

| 生成回归及记录 | auto 匹配位置数 | all 匹配位置数 |
|---|---:|---:|
| [512 贪心和缓存](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-greedy.txt) | 256 | 256 |
| [512 中文采样，种子 71](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-zh512.txt) | 64 | 64 |
| [157 中文采样及每 73 行检查点](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-sample.txt) | 192 | 192 |
| [61 及每 32 行检查点](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-short.txt) | 128 | 128 |
| [重复文本和后续分歧](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-history.txt) | 384 | 384 |
| [3070 及每 1023 行检查点](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-step.txt) | 256 | 256 |
| [512 代码 → 256](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-code256.txt) | 256 | 256 |
| [8192 代码 → 64](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-longcode.txt) | 64 | 64 |
| [32768 英文 → 256](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-longen.txt) | 256 | 256 |
| [131072 数学 → 64](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-longmath.txt) | 64 | 64 |

另用[第二组 32K 英文提示](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/verify-en-notes.txt)各核对 256 个位置，合计每种模式 2176 个位置全部一致。

[内核选择记录](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/modes.json)还检查了标准路径前 16 个输出与优化前构建一致，分块路径能在 SSD 恢复同样的输出。强制分块时，FP32 激活或 FP32 KV 会报错。自动选择遇到 FP32 KV 时回退到标准路径。两个内核以同一缓存目录和 salt 试跑，未复用对方的快照。

- [短提示 61 → 66](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-short.txt)在每 32 个位置存一次快照，跨越短提示的专家分组阈值。[3070 → 3075](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-step.txt)每 1023 个位置存一次快照，跨越 KV 页，追加时只重算最后 14 行。返回更短的完整提示时重算行数为 0。
- [历史复制](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-history.txt)检查重复文本、变化编号和回答分歧。`auto` 触发 12 次长复制，`all` 没有触发。两种模式各 384 个位置与关闭草稿时相同。
- [8K 缓存](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-cache.txt)覆盖冷请求、RAM 命中、SSD 重启、追加后重启、损坏回退和修复。追加 5 个 token 复用 180 MiB 封存 KV。[128K 缓存](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/verify-cache128.txt)以内存和磁盘各 4096 MiB 的配额实测了 131072 个输入以及追加 5 个 token 后的恢复，复用 2880 MiB 封存 KV。这是单独的正确性回归。首次保存大快照时，后台写入耗时 1694 ms，其中 1147 ms 仍需在解码后等待。完整提示的内存命中首 token 为 4.30 ms，SSD 重启命中为 3158 ms。该次 SSD 恢复的解码仅为 15.27 tok/s，这条记录没有配对的 Splash 性能数据。

### 严格短答检查

[12 道严格短答题](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/quality-short.json)每题最多生成 48 个 token。BQEngine、关闭草稿的 BQEngine 和 Splash 均为 10/12。中文、英文、数学分别为 3/3，编程为 1/3。按原题和原判分规则将上限提升至 256 后，[编程](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/quality-code.json)仍为 1/3，[数学](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/quality-math.json)仍为 3/3。这些小样本不能代表开放式生成的整体质量。

- 奇数平方和题要求只输出 `35`。BQEngine 给出 `**35**`，Splash 给出 `**55**`，均未通过逐字比对。
- 字符串切片题要求只输出 `beh`。两端 48 个 token 时均被截断。提高上限后，两端给出正确字符串并附带解释，仍不符合格式要求。
- 所有短答和复测都逐项核对了 BQEngine 开关草稿的确认 ID、文本及判分。

### 相同前缀长度下的续写

[Splash 的缓存查找](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/engine/Cache.cpp#L270-L290)会留出至少一个输入位置重算本次请求的锚点分数，再按整页复用。[循环状态检查点](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/engine/Engine.cpp#L818-L822)也有相同的边界。BQEngine 的完整快照保留首个预测。上面的重复提示测试因此出现 512 / 480 和 8192 / 8160 的命中差异。

为单独观察追加，测试使用相同的前缀和一个不同的后续 ID 给两端建立缓存。BQEngine 通过 `--cache-step` 在分叉处存检查点。计时请求仍使用原始 512 或 8192 个输入 ID。每轮都要求两端恰好命中 480 或 8160 个位置，双方都要处理 32 个新输入。两项各预热 3 对并测量 10 对。

| 已复用 + 追加 | 首 token ms | 解码 tok/s | 总耗时 ms | 总耗时相对 Splash | 两端全文相同 |
|---|---:|---:|---:|---:|---:|
| [RAM 480 + 32](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/matched-480.jsonl) | 100.87 / 82.77 | 156.29 / 145.14 | 503.50 / 516.77 | -2.6% | 0/10 |
| [SSD 8160 + 32](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/matched-8160.jsonl) | 151.31 / 138.43 | 146.28 / 169.14 | 590.11 / 510.40 | +15.6% | 0/10 |

| 场景 | 查找和校验 ms | 恢复 ms | 保存新快照 ms | 与 BQ 完整命中全文相同次数 |
|---|---:|---:|---:|---:|
| RAM 480 + 32 | 0.00 | 4.20 | 5.07 | 10 |
| SSD 8160 + 32 | 31.31 | 13.37 | 6.99 | 10 |

还对照了[冷请求、重复完整提示及等长前缀续写的输出摘要](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/cache-variants.json)。在 512 和 8192 两种长度下，计时请求的输入 ID、采样和输出上限保持不变。BQEngine 的三种缓存条件各生成同一份文本，每次均调用主模型 14 次。Splash 在每种条件内的 10 次全文都相同，切换条件后每种长度分别出现 3 份文本。按上述顺序，512 输入时 Splash 报告 14、13、15 轮，8192 输入时报告 13、14、12 轮。因此即使命中量相同，后续解码的工作量仍可能不同。衡量缓存恢复优先看首 token。

后台写入借鉴 [Splash 的 WriteBehind](https://github.com/incoai/splash/blob/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime/engine/WriteBehind.cpp)。主线程导出独立的 CPU 快照，最后一次 SSD 写入和解码重叠。中间快照仍同步写盘。CLI 在返回完成标记前等待写入结果。原有 Rust `Session::begin` 接口仍同步保存。

为单独衡量写盘调度，以[第一版分块](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/pre-index/diagnostics/matched-8160.jsonl)和当时相同内核的[同步写盘版](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/sync-store/diagnostics/matched-8160.jsonl)为对照，SSD 追加 32 个输入时，首 token 从 201.75 降至 144.22 ms，缩短 28.5%。首 token 前的保存耗时从 59.78 降至 7.03 ms。后台写入中位数 54.23 ms，请求结束前等待 0.017 ms。总耗时从 632.22 降至 575.25 ms。10 对新旧输出、提议数、接受数和轮数都一致。见[分段统计](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/write-behind.json)。

最终构建的 SSD 等长续写首 token 分别为 151.31 和 138.43 ms，P95 为 164.88 和 141.39 ms。BQEngine 在首 token 前保存快照的中位数为 6.99 ms，后台写入 58.48 ms，结束前等待 0.018 ms。总耗时相对 Splash 仍高 15.6%。表中各时段分别取中位数，不能直接相加。

### 有无草稿的独立对照

两组均用 BQEngine 的分块主模型，每组内使用相同的 512 个输入 ID、最多 64 个输出和 `auto` 模式。按 **关闭 / 开启 DFlash2** 排列。每组独立预热 3 对，测量 10 对，逐对交换先后顺序。含预热的所有对照中，确认 ID 和完整文本均一致。表中的倍数按解码中位数相除。

| 场景 | 首 token ms | 解码 tok/s | 解码加速倍数 | 总耗时 ms |
|---|---:|---:|---:|---:|
| [代码贪心](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/draft-gain.json) | 596.53 / 602.84 | 53.64 / 143.51 | 2.68× | 1772.04 / 1041.81 |
| [中文采样，种子 71](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/draft-gain-zh.json) | 587.89 / 592.45 | 53.63 / 62.60 | 1.17× | 1762.33 / 1599.02 |

### 固定种子之外的采样

为了检验种子 71 能否代表其他中文续写，固定同一个中文提示和温度 0.65，换用[种子 1 到 16](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/sampling-1-16.jsonl)。每个种子只运行一对，奇数先运行 BQEngine，偶数先运行 Splash。每个进程仍单独预热。每端均确认 64 个输出。以下统计按种子取中位数，不能当作同一请求的 16 次重复测量。

| 引擎 | 解码中位数 tok/s | 各个种子的范围 tok/s | 主模型次数或轮数 | 含收尾 ms/次 | 接受数 | 提议数 |
|---|---:|---:|---:|---:|---:|---:|
| BQEngine | 78.95 | 56.12–110.09 | 27 | 30.06 | 36 | 145 |
| Splash | 84.39 | 61.65–102.82 | 26 | 28.62 | 37 | 166 |

16 对中，BQEngine 解码更快的有 6 对，两端全文相同的有 1 对。两端解码中位数的相对差为 -6.5%。种子 71 的解码差距为 27.3%，比这组跨种子统计更大。BQEngine 主模型调用次数少于 Splash 报告轮数的有 6 对，其中 6 对解码更快。种子 10 是唯一全文相同的一对。BQEngine 用了 27 次主模型调用，Splash 报告 27 轮，解码分别为 81.20 和 82.72 tok/s。

## 各项统计

### 冷请求预填充

预填充速率为输入长度除以客户端首 token 时间。命中缓存时不对比该速率。

| 冷请求 | 预填充 tok/s | 预填充相对 Splash | 首 token 用时相对 Splash |
|---|---:|---:|---:|
| 代码 512 → 64 冷 auto | 850.99 / 846.87 | +0.5% | -0.5% |
| 代码 512 → 64 冷 all | 850.99 / 846.70 | +0.5% | -0.5% |
| 代码 512 → 256 冷 auto | 833.60 / 823.78 | +1.2% | -1.2% |
| 中文采样 512 → 64 冷 auto | 865.26 / 860.22 | +0.6% | -0.6% |
| 代码 8192 → 64 冷 all | 881.09 / 881.63 | -0.1% | +0.1% |
| 英文 32768 → 256 冷 auto | 856.65 / 858.09 | -0.2% | +0.2% |
| 数学 131072 → 64 冷 all | 821.12 / 827.64 | -0.8% | +0.8% |

### 延迟分布与波动

每端各 10 次正式测量。P95 按最近秩计算，此处为 10 次中的最大值。标准差为样本标准差。

| 场景 | 首 token P95 ms | 首 token 标准差 ms | 总耗时 P95 ms | 总耗时标准差 ms | 解码标准差 tok/s |
|---|---:|---:|---:|---:|---:|
| 代码 512 → 64 冷 auto | 603.08 / 619.35 | 0.81 / 4.73 | 1043.45 / 1037.82 | 1.78 / 5.53 | 0.61 / 1.35 |
| 代码 512 → 64 冷 all | 602.43 / 605.28 | 0.70 / 0.49 | 1005.97 / 1013.18 | 1.46 / 2.76 | 0.56 / 1.11 |
| 代码 512 → 256 冷 auto | 625.64 / 633.23 | 8.98 / 9.86 | 2221.26 / 2120.51 | 10.80 / 24.24 | 0.79 / 3.01 |
| 中文采样 512 → 64 冷 auto | 593.44 / 596.17 | 1.07 / 0.46 | 1600.62 / 1337.46 | 3.24 / 4.65 | 0.20 / 0.54 |
| 代码 512 → 64 RAM all | 6.93 / 83.46 | 0.87 / 0.27 | 404.98 / 463.51 | 1.95 / 1.58 | 0.74 / 0.71 |
| 代码 8192 → 64 冷 all | 9451.65 / 9357.14 | 49.22 / 23.01 | 9883.66 / 9768.25 | 49.36 / 26.32 | 0.34 / 2.67 |
| 代码 8192 → 64 SSD all | 48.74 / 141.58 | 6.91 / 3.10 | 479.99 / 573.70 | 6.88 / 4.82 | 0.57 / 0.95 |
| 英文 32768 → 256 冷 auto | 38310.48 / 38252.34 | 21.53 / 29.22 | 39512.38 / 39842.41 | 21.69 / 46.54 | 0.38 / 3.05 |
| 数学 131072 → 64 冷 all | 159785.17 / 158441.97 | 99.47 / 30.67 | 160281.93 / 158927.37 | 103.15 / 29.20 | 4.92 / 0.80 |

代码 512 → 256 的一次测试在 Splash 请求完成后读到不一致的 Darwin 进程内存计数，整组作废。[中断的原始记录](../benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/diagnostics/interrupted/code-512-auto-cold-256.jsonl)保留在单独目录中。脚本现对这类异常在请求计时外复读一次，仍异常就报错。表中该组从 3 对预热开始重新测量。

### 128K 数学的逐对结果

每轮均为 131072 个输入、64 个输出的冷请求。BQEngine 的解码速度范围为 126.07–138.80 tok/s，Splash 为 127.84–130.49 tok/s。BQEngine 在 8/10 对中解码更快，在 0/10 对中总耗时更短。每对均先运行 BQEngine。波动可能同时受到进程启动顺序、文件缓存和设备状态的影响。

| 正式轮次 | 首 token ms | 解码 tok/s | 总耗时 ms | 次数或轮数 | 两端全文 |
|---|---:|---:|---:|---:|---:|
| 1 | 159442.38 / 158397.26 | 137.80 / 130.26 | 159899.55 / 158880.91 | 14 / 15 | 相同 |
| 2 | 159785.17 / 158441.97 | 126.82 / 129.79 | 160281.93 / 158927.37 | 14 / 15 | 相同 |
| 3 | 159496.89 / 158344.57 | 126.07 / 128.90 | 159996.60 / 158833.33 | 14 / 15 | 相同 |
| 4 | 159626.03 / 158371.97 | 138.14 / 129.36 | 160082.09 / 158858.98 | 14 / 15 | 相同 |
| 5 | 159641.99 / 158336.96 | 138.35 / 128.59 | 160097.35 / 158826.89 | 14 / 15 | 相同 |
| 6 | 159696.34 / 158383.34 | 138.20 / 130.49 | 160152.21 / 158866.13 | 14 / 15 | 相同 |
| 7 | 159572.48 / 158371.85 | 137.68 / 129.86 | 160030.06 / 158856.98 | 14 / 15 | 相同 |
| 8 | 159535.62 / 158345.92 | 137.63 / 129.44 | 159993.38 / 158832.62 | 14 / 15 | 相同 |
| 9 | 159650.54 / 158365.43 | 138.80 / 129.71 | 160104.44 / 158851.12 | 14 / 15 | 相同 |
| 10 | 159625.05 / 158361.96 | 137.95 / 127.84 | 160081.75 / 158854.75 | 14 / 15 | 相同 |

### 内存与实际复用量

内存取正式测量的最大值。引擎口径为 BQEngine 记录的 Metal 峰值与 Splash 上报的 `memory_actual.peak_bytes`。进程口径为 Darwin 统计的单个进程生命周期峰值，启动器和工作进程取较大者。不同口径存在重叠。文件映射、主机缓存和临时分配的覆盖范围有差异。

| 场景 | 复用 token 数 | 引擎峰值 GiB | 单进程峰值 GiB | Splash 热状态 |
|---|---:|---:|---:|---:|
| 代码 512 → 64 冷 auto | 0 / 0 | 23.30 / 23.80 | 23.47 / 23.98 | nominal |
| 代码 512 → 64 冷 all | 0 / 0 | 23.30 / 23.80 | 23.47 / 23.98 | nominal |
| 代码 512 → 256 冷 auto | 0 / 0 | 23.30 / 23.80 | 23.47 / 23.98 | nominal |
| 中文采样 512 → 64 冷 auto | 0 / 0 | 23.30 / 23.80 | 23.47 / 23.98 | nominal |
| 代码 512 → 64 RAM all | 512 / 480 | 23.30 / 23.86 | 23.61 / 24.04 | nominal |
| 代码 8192 → 64 冷 all | 0 / 0 | 23.46 / 23.98 | 23.66 / 24.17 | nominal |
| 代码 8192 → 64 SSD all | 8192 / 8160 | 23.46 / 24.25 | 23.95 / 24.47 | nominal |
| 英文 32768 → 256 冷 auto | 0 / 0 | 23.98 / 24.46 | 24.19 / 24.65 | nominal |
| 数学 131072 → 64 冷 all | 0 / 0 | 26.09 / 26.42 | 26.30 / 26.61 | nominal |

## 复核方法

测试于本地时间 2026 年 12 月 29 日至 30 日在同一台机器上进行。每个场景的配置记录了 UTC 开始时间。原始记录在本机 `benchmarks/results/2026-12-29/qwen4-xl-splash-tiles/`。结果目录按仓库忽略规则保存在本地。另有[含复核脚本的原始数据包](../benchmarks/results/2026-12-29/qwen4-xl-splash-evidence.zip)。报告复核步骤见[运行说明](../README.md#生成回归和独立对照)。以下 SHA-256 对应本次实际使用的构建和文件。

| 文件或构建 | SHA-256 |
|---|---|
| Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf | `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6` |
| Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| model.safetensors | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| config.json | `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` |
| BQEngine 优化前 | `4a5bebdaea4149a9d4d8e0db17c44a7f13d6d1aa8b088e47d2a204bedb4322d4` |
| BQEngine 中间版 | `ade4543f521dc41acd21df229939dfec8a571e712b354edfaeb664867c109c64` |
| BQEngine 移植后 | `e389fc57a615bb67249cb2c050375b272a85aee4b148ad837db2317125412016` |
| BQEngine 第一版分块 | `b554c4066d3d579eb96030d2184b4e919f63f1d44d874e50c780efa79287b085` |
| BQEngine 同步保存对照 | `04e9f54a9c0d4022fd22065ceb69cb3d1e62ec2a7f991fae8380cdde49b4a28a` |
| Splash 1.9.3 Metal 库 | `965cb667660227a3b5d2be196eb52d1cbe14e658e1ba1e60fb0fa9dc57249a54` |

### 重跑性能对照

先按[模型运行说明](../README.md#qwen4-本地生成与缓存)设置 `MODEL`、`DRAFT` 并构建 Release。在项目根目录运行，输出到新目录。对照时每次只运行一个模型进程。32K 和 128K 冷请求需要反复读取完整前缀，耗时较长。

```sh
OUT=$(mktemp -d target/qwen4-pairs.XXXXXXXX)
compare_qwen4() {
  python3 -B benchmarks/compare.py --bin target/release/bqengine \
    --model "$MODEL" --draft "$DRAFT" --activations bf16 --record-text \
    --out "$OUT/$1.jsonl" --case "$2" --tokens "$3" --generate "$4" --context "$5" \
    --memory "$6" --rows "$7" --cache "$8" --temperature "$9" --seed "${10}"
}
compare_qwen4 code-512-auto-cold code 512 64 8192 27648 auto cold 0 42
compare_qwen4 code-512-all-cold code 512 64 8192 27648 all cold 0 42
compare_qwen4 code-512-auto-cold-256 code 512 256 8192 27648 auto cold 0 42
compare_qwen4 zh-512-auto-cold-sampled zh 512 64 8192 27648 auto cold 0.65 71
compare_qwen4 code-512-all-hot code 512 64 8192 27648 all hot 0 42
compare_qwen4 code-8192-all-cold code 8192 64 9216 27648 all cold 0 42
compare_qwen4 code-8192-all-ssd code 8192 64 9216 27648 all ssd 0 42
compare_qwen4 en-32768-auto-cold en 32768 256 33792 27648 auto cold 0 42
compare_qwen4 en-notes-32768-auto-cold en-notes 32768 256 33792 27648 auto cold 0 42
compare_qwen4 math-131072-all-cold math 131072 64 132096 32768 all cold 0 42
python3 -B benchmarks/report.py --same-build "$OUT"/*.jsonl
python3 -B benchmarks/verify.py --model "$MODEL" --draft "$DRAFT" --activations bf16 \
  --case en-notes --single --tokens 32768 --generate 256 --context 33792 --memory 27648
```

等长前缀测试和短答复测使用同一个构建。下列缓存命令额外检查建缓存的输入 ID 以及每一对结果实际复用的长度。

```sh
python3 -B benchmarks/compare.py --model "$MODEL" --draft "$DRAFT" --record-text \
  --case code --tokens 512 --context 8192 --generate 64 --rows all --cache hot \
  --cache-prefix-tokens 480 --out "$OUT/matched-480.jsonl"
python3 -B benchmarks/compare.py --model "$MODEL" --draft "$DRAFT" --record-text \
  --case code --tokens 8192 --context 9216 --generate 64 --rows all --cache ssd \
  --cache-prefix-tokens 8160 --out "$OUT/matched-8160.jsonl"
python3 -B benchmarks/quality.py --model "$MODEL" --draft "$DRAFT" --memory 27648 \
  --rows all --generate 48 --check-target --out "$OUT/quality-short.json"
for group in code math
do
  python3 -B benchmarks/quality.py --model "$MODEL" --draft "$DRAFT" --memory 27648 \
    --rows all --generate 256 --check-target --group "$group" --out "$OUT/quality-$group.json"
done
python3 -B benchmarks/report.py --same-build "$OUT"/*.jsonl "$OUT"/quality-*.json
```

独立草稿开关和多种子测试需要上面的代码及中文冷请求记录。开关对照要求两次运行的确认 ID、文本逐项相同。种子扫描每个种子各一次，不参与正式场景的统计。将下面命令中的 `--out` 换成 `--check` 可复核已有文件。

```sh
python3 -B benchmarks/draft_gain.py "$OUT/code-512-auto-cold.jsonl" \
  --model "$MODEL" --draft "$DRAFT" --out "$OUT/draft-gain.json"
python3 -B benchmarks/draft_gain.py "$OUT/zh-512-auto-cold-sampled.jsonl" \
  --model "$MODEL" --draft "$DRAFT" --out "$OUT/draft-gain-zh.json"
python3 -B benchmarks/seed_sweep.py "$OUT/zh-512-auto-cold-sampled.jsonl" \
  --model "$MODEL" --draft "$DRAFT" --out "$OUT/sampling-1-16.jsonl"
```

### 模块检查

- Rust 定向检查通过 33 项，覆盖共享 GGUF、Qwen4 与 Inkling 分块、候选、循环状态回放和检查点。其中 17 项另在 Metal API 与 Shader 校验下通过。缓存模块的 6 项检查覆盖页共享、损坏恢复、后台写入失败和退出时等待。
- Python 对照脚本的 13 项定向检查通过，覆盖候选树、计数、内核选择、缓存分叉、构建比较、采样顺序、内存计数、不同观测记录和判分。另对实测文件运行离线复核。未运行全仓测试。
