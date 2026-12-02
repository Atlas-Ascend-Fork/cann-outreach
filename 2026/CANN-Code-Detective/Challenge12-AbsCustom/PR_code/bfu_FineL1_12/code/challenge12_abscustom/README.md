# challenge12_abscustom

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

## 算子: abscustom

实现 Ascend C Abs 绝对值算子，支持 float16 / float32 数据类型。完成输出形状推导、Tiling 数据配置以及 Kernel 侧的数据搬运与计算流程。Kernel 采用 CopyIn → Compute → CopyOut 的处理流程，通过 TQue 和 LocalTensor 管理 UB 数据，实现全局内存与统一缓冲区之间的数据搬运。计算阶段基于 Ascend C Abs 向量接口实现绝对值计算（y=|x|），并根据实际 AIV Vector Core 数量进行多核任务切分，合理分配各计算核的数据处理范围，支持输入形状为 (8, 2048) 的张量计算。针对 float16 / float32 两种数据类型进行相应的计算与数据搬运处理，最终将计算结果从 UB 搬回 GM，完成 Abs 绝对值算子的开源仓规范化实现。

CANNJudge 测试已通过，验证结果为 PASS。
