# silu

提交团队: 上海交通大学
提交者: JfanLiu


## 算子实现介绍

基于 Ascend C 实现 SiLU：先 Sigmoid 再 Mul，支持 FP16/FP32 双模板分支；Tiling 按 core 均分并将 UB 块按 32B 对齐，Kernel 侧双缓冲搬运；同时提供 infershape 与 tiling 数据实现。
