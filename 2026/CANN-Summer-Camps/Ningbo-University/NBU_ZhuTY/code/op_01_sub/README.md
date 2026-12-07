# op_01_sub

提交团队: 宁波大学
提交者: 朱天洋


## 算子实现介绍

本算子基于 Ascend C 实现二维张量的逐元素减法运算，计算公式为 \(z=x-y\)。输入张量 `x`、`y` 与输出张量 `z` 的形状均为 `(8, 2048)`，支持 `float32` 和 `float16` 两种数据类型，数据格式为 ND。内核采用 `CopyIn—Compute—CopyOut` 流水结构：首先通过 `DataCopy` 将输入数据从 Global Memory 搬运至 Unified Buffer，随后调用 `AscendC::Sub` 完成向量化减法，最后将结果写回 Global Memory。实现使用模板分别适配 `float` 和 `half`，并根据运行时 dtype 自动选择对应计算路径；同时结合可用 Vector Core 数量进行 1、2、4 或 8 核并行切分，每个核以 2048 个元素为 tile 执行计算，从而保证数据对齐、计算正确性和并行执行效率。
