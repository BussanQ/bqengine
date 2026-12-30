# 内置的模型计算图

`graph/` 的来源是 [incoai/splash 1.9.3](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime)，采用 [Apache-2.0](LICENSE)，第三方组件见 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)。保留上游 C++ 命名空间，便于核对后续内核修复。

只编译模型、算子、Metal、内存与批处理相关的库代码。没有上游主程序、网络服务、安装器或 Python。BQEngine 将 Protocol.hpp 裁剪为加载错误类型，将 MetalBackend.mm 改为按函数名选择内置的 Metal 库。构建脚本展开本地头文件并嵌入源码，设备端使用系统 Metal 编译器，不查找任何外部 metallib。Rust 接口和生命周期管理在上层 crate。

ModelDescriptor.mm 增加了仅凭元数据检查主模型和草稿配对的分支，加载时仍会校验真实权重。
