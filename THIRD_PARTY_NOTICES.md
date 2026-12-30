# 第三方源码说明

BQEngine 自有代码的授权见根目录 [LICENSE](LICENSE)。下列移植代码保留各自授权。

本仓库采用 [incoai/splash 1.9.3](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec) 的部分源码。对应提交为 `0f6074d4fb75d46f692ba410fe993916ae7b6cec`。原项目的 [Apache 2.0 授权](crates/bq-models/native/LICENSE)和[第三方声明](crates/bq-models/native/THIRD_PARTY_NOTICES)随代码提供。原声明中涉及其他目录的说明仅适用于实际引入的组件。

| 本仓库路径 | 来源与变更 |
|---|---|
| [bq-models/native/graph](crates/bq-models/native/README.md) | 上游 `runtime` 的计算图、算子、设备与缓存。保留库代码，裁剪启动错误类型，增加内置 Metal 编译和配置预检 |
| [bq-models/bridge](crates/bq-models/bridge/runtime.mm) | 参考 `runtime/engine/Bootstrap.mm` 组织资源，改成 Rust 进程内接口，去掉进程协议和服务循环 |
| [bq-vision](crates/bq-vision/native/README.md) | `runtime/VideoFrames`，限制外部引用与源帧尺寸。Rust 网格和取帧规则参考 `server/images.py`、`server/videos.py` |
| [bq-hub](crates/bq-hub/src/config.rs)、[bq-tokenizer](crates/bq-tokenizer/templates/README.md) | `install/gguf.py` 的配置转换与分词模式、`server/nemochonk.jinja` 和对话标记 |
| [bq-sampling](crates/bq-sampling/src/lib.rs) | `server/constraints.py` 的逐分支掩码逻辑，改为调用 Rust llguidance |
| [bq-dflash](crates/bq-dflash/src/selector.rs) 与直接 Rust 路径 | 单请求候选选择和 Metal 移植。每个内核的来源见 [Qwen4](kernels/qwen4/splash/README.md) 和 [Inkling](kernels/inkling/splash/README.md) |

分发时请随源码或二进制保留所用组件的授权与声明。模型、词表和适配器由宿主提供，各自适用其发布方的授权。
