# 第三方源码说明

BQEngine 自有代码的授权见根目录 [LICENSE](LICENSE)。下列移植代码保留各自授权。

本仓库采用 [incoai/splash 1.9.3](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec) 的部分源码。对应提交为 `0f6074d4fb75d46f692ba410fe993916ae7b6cec`。原项目的 [Apache 2.0 授权](crates/bq-models/native/LICENSE)和[第三方声明](crates/bq-models/native/THIRD_PARTY_NOTICES)随代码提供。原声明中涉及其他目录的说明仅适用于实际引入的组件。

| 本仓库路径 | 来源与变更 |
|---|---|
| [bq-models](crates/bq-models/native/README.md) | 以 Rust 移植上游 `runtime` 的模型、算子规划、权重转换、设备与缓存管理、批调度和进程内接口。保留 Metal 着色器和设备侧 ABI，构建时生成 Rust 参数结构并嵌入着色器 |
| [bq-vision](crates/bq-vision/native/README.md) | 以 Rust 移植 `runtime/VideoFrames` 的解码流程，限制外部引用与源帧尺寸。网格和取帧规则参考 `server/images.py`、`server/videos.py` |
| [bq-hub](crates/bq-hub/src/config.rs)、[bq-tokenizer](crates/bq-tokenizer/templates/README.md) | `install/gguf.py` 的配置转换与分词模式、`server/nemochonk.jinja` 和对话标记。分词和历史复用参考 `server/tokenization.py`、`server/replies.py` 和 `server/chat_templates.py` |
| [bq-sampling](crates/bq-sampling/src/lib.rs) | `server/constraints.py` 的逐分支掩码逻辑与编译缓存策略，改为调用 Rust llguidance |
| [请求默认值](crates/bq-api/src/defaults.rs) 与[调度](crates/bq-models/src/runtime.rs) | 参考 `install/families.py`、`server/frontend.py`、`server/backend.py`、`engine/EngineMemory.cpp` 和 `engine/WriteBehind.hpp` 的采样、思考与缓存策略 |
| [工具语法](crates/bq-sampling/src/tools.rs)与[调用解析](crates/bq-engine/src/calls.rs) | 参考 `server/tool_schema.py`、`server/chat_format.py` 和 `server/output.py` 的原生调用格式及约束策略，用 Rust 实现 |
| [bq-dflash](crates/bq-dflash/src/selector.rs) 与直接 Rust 路径 | 单请求候选选择和 Metal 移植。每个内核的来源见 [Qwen4](kernels/qwen4/splash/README.md) 和 [Inkling](kernels/inkling/splash/README.md) |

分发时请随源码或二进制保留所用组件的授权与声明。模型、词表和适配器由宿主提供，各自适用其发布方的授权。
