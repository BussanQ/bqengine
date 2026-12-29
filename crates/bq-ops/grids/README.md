# GGML IQ 码本

`iq.bin` 是 [ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/4ce0974e706b419540b3b3e94d08210963761654/ggml/src/ggml-common.h) 中五组定长查表数据的小端字节，按表中顺序拼接。原始数据遵循同目录的 [MIT 许可](LICENSE)。CPU 和 Metal 读取同一份数据，不依赖 ggml 运行时。

| 表名 | 起始字节 | 条目数 | 每条字节 |
|---|---:|---:|---:|
| iq1s_grid | 0 | 2048 | 8 |
| iq2xxs_grid | 16384 | 256 | 8 |
| iq2xs_grid | 18432 | 512 | 8 |
| iq2s_grid | 22528 | 1024 | 8 |
| iq3xxs_grid | 30720 | 256 | 4 |

共 31744 字节，SHA-256 为 `9b3dc87ef512e3768de36ab05143a79a96824704467cb28695028a45158d8bb5`。
