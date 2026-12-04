# quantbmmv3p

提交团队: 上海交通大学
提交者: michellebao


## 算子实现介绍

本算子面向 W8A8 Per-Token 动态量化矩阵乘场景，使用昇腾 910B 的 Cube 单元执行 INT8×INT8 矩阵乘，并在 INT32 精度下完成累加，避免中间结果提前转换为低精度。计算结果随后进入 Vector 流程，先转换为 FP32，再分别乘以 per-channel scale 和 per-token pertoken_scale，最后转换为 FP16 输出。实现支持 2D～6D 输入、批量维广播、四种转置组合以及非对齐尾块，并根据输入 shape 动态配置 Matmul tiling、矩阵分块和多核任务划分，以兼顾计算精度、内存访问效率和不同规模矩阵的适配性。
