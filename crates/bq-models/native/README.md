# 内置 Metal 着色器

[graph/metal](graph/metal) 的内核和参数定义取自 [incoai/splash 1.9.3](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime)，采用 [Apache-2.0](LICENSE)，第三方组件见 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)。保留上游内核路径、入口和设备数据布局，移除头文件里的宿主定义。仿射权重转换内核与单流路径共用。加载时根据模型家族、路由方式和设备代际选择需要编译的源文件及专家内核入口。

[构建脚本](../build.rs) 展开本地头文件并嵌入 Metal 源码，同时生成 Rust 着色器参数和量化格式表。运行时由 [gpu](../src/gpu.rs) 通过 objc2-metal 创建系统 Metal 库和计算流水线，不需要外部 metallib。

纯文本模型加载时，权重规划器汇总目标和草稿投影实际使用的格式，包含转换后的 Q8_0 和 AF4。编译器按这份清单生成投影和专家内核，词嵌入及重排内核仍保留完整格式。带视觉塔或 trellis 编码的模型保留完整格式集合。空闲卸载后重新加载时会核对投影格式，避免误用已编译的流水线。

[模型运行时](../src/runtime.rs)、[权重转换](../src/weights.rs)、[算子调度](../src/ops.rs)、[视觉编码](../src/vision.rs) 和 [状态管理](../src/state.rs) 根据同一版本的模型与执行逻辑移植为 Rust。命令行、服务和外部进程协议由宿主自行组织。
