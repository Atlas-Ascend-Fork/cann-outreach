# silu

提交团队: 北京林业大学
提交者: FineL1


## 算子实现介绍

# 北京林业大学

## 团队信息

- 提交者: FineL1 ([L18931862188@163.com](mailto:L18931862188@163.com))
- 身份: 学生
- 单位: 北京林业大学

## 成员

- FineL1 (FineL1): 提交者, [L18931862188@163.com](mailto:L18931862188@163.com)

## 算子: SiLUCustom

实现 Ascend C SiLU 激活算子，支持 float16 / float32 数据类型，输入输出 Tensor 形状均为 (8, 2048)，采用 ND 数据格式。完成算子输出形状推导、Tiling 数据配置以及 Kernel 侧的数据搬运与计算流程。Kernel 采用 CopyIn → Compute → CopyOut 的流水处理方式，通过 TQue 和 LocalTensor 管理 UB 数据，实现输入数据搬运、计算及输出回写。计算阶段基于 Ascend C Sigmoid 接口实现 Sigmoid 激活，并结合 Mul 向量计算完成 y = x * sigmoid(x) = x / (1 + exp(-x))。针对 float16 数据类型，采用 float32 中间精度进行计算，最终转换为 float16 输出；针对 float32 数据类型，直接进行计算。同时对数据分块、核间任务划分及 UB 缓冲配置进行优化，在保证计算精度的基础上提升算子执行效率，完成 SiLU 激活算子的开源仓规范化实现。

CANNJudge 测试已通过，验证结果为 PASS。
