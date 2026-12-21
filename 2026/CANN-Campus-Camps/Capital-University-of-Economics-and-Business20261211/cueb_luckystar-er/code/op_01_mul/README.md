# op_01_mul

提交团队: 首都经济贸易大学
提交者: lakistar-er


## 算子实现介绍

算子实现逐元素乘法 `z = x × y`，支持 `float32` 和 `float16`。Host 启动 8 个向量核，将输入均分给各核。每核划分为 8 个逻辑块，采用双缓冲，每核循环 16 次，依次将数据从 GM 搬入 UB、调用 `AscendC::Mul` 计算，再将结果写回 GM。

Tiling 策略为 `tileLength = totalLength / (8 × 8 × 2)`。每次搬运的字节数按 32 B 对齐，因此 Host 在启动前检查总元素数，`float32` 须为 1024 的倍数，`float16` 须为 2048 的倍数。
