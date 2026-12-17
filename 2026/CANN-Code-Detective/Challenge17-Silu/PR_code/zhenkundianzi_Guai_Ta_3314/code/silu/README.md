# silu

提交团队: 武汉贞坤电子有限公司
提交者: TangYunCheng


## 算子实现介绍

Silu（Sigmoid Linear Unit）是 YOLO 系列与 Transformer 中常用的激活函数，数学表达式为 y = x · sigmoid(x)。本算子基于 Ascend C 在昇腾 NPU 上实现，输入张量 x 形状为 (8, 2048)、数据格式 ND，支持 float32 与 float16 两种数据类型，输出同形状张量 y。Kernel 采用 Sigmoid + Mul 两步复合计算，并复用输出 Tensor 暂存 sigmoid(x) 中间结果，减少 UB 内存占用；Host 侧完成形状推导与按核/UB 分块 Tiling，通过双缓冲队列实现搬运与计算流水并行，在 ascend910b 上高效运行。
