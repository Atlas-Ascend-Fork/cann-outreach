# clipbyvalue

提交团队: 北京林业大学
提交者: FineL1


## 算子实现介绍

# 北京林业大学

## 团队信息

- 提交者: FineL1 (L18931862188@163.com)
- 身份: 学生
- 单位: 北京林业大学

## 成员

- FineL1 (FineL1): 提交者, L18931862188@163.com

## 算子: clipbyvalue

- 提交者: FineL1 ([L18931862188@163.com](mailto:L18931862188@163.com))
- 身份: 学生
- 单位: 北京林业大学
- FineL1 (FineL1): 提交者, [L18931862188@163.com](mailto:L18931862188@163.com)
实现 Ascend C ClipByValue 数值裁剪算子，支持 float16 / float32 数据类型，输入为三个形状均为 (8, 2048) 的 Tensor，分别为原始输入 x、裁剪下界 clip_value_min 和裁剪上界 clip_value_max，输出为裁剪结果 y。完成输出形状推导、Tiling 数据配置以及 Kernel 侧三输入数据搬运与计算流程；Kernel 采用 CopyIn → Compute → CopyOut 的流水处理方式，通过 TQue 和 LocalTensor 管理 UB 数据，实现三个输入队列与一个输出队列的数据管理。计算阶段复用 Ascend C Min / Max 向量计算接口，首先执行 Min(x, clip_value_max)，再执行 Max(result, clip_value_min)，实现逐元素裁剪公式 y = max(min(x, clip_value_max), clip_value_min)，无需额外临时 Tensor，最终将计算结果从 UB 搬回 GM，完成 ClipByValue 算子的开源仓规范化实现。

CANNJudge 测试已通过，验证结果为 PASS。
