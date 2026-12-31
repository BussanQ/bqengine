# Apple 媒体解码

[视频解码](../src/apple/movie.rs) 根据 [incoai/splash 1.9.3](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec/runtime) 的 VideoFrames 移植为 Rust，遵循 [Apache-2.0](../../bq-models/native/LICENSE)。BQEngine 增加源帧像素上限，并禁用容器对外部媒体的引用。[PDF 解码](../src/apple/document.rs) 和视频解码只从内存或引擎自己创建的本地临时文件读取，不接收远程 URL。
