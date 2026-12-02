# addcmul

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

## 算子: AddcmulCustom

实现 Ascend C Addcmul 组合计算算子，支持 float16 / float32 数据类型。算子接收三个输入张量 input、x1 和 x2，以及浮点标量属性 value，完成计算 y = input + value * x1 * x2，支持输入输出形状为 (8, 2048) 的 ND 格式张量。完成输出形状推导、Tiling 数据配置以及 Kernel 侧的数据搬运与计算流程；Host 侧根据输入数据类型、昇腾 AI Core 核心数量及 UB 容量进行数据切分和 Tile 配置，并将 value 属性传递至 Kernel。Kernel 侧采用 LocalTensor 和 TBuf 管理 UB 缓冲区，通过 GM → UB → Vector Compute → UB → GM 的执行流程完成数据处理，并利用显式流水线事件同步保证数据搬运与向量计算之间的执行顺序。计算阶段针对 float32 使用 Mul、Muls 和 Add 向量接口完成组合运算；针对 float16 采用 FP32 中间计算精度，最后转换回 float16 输出。在保证计算精度的基础上，减少不必要的队列管理和流水线调度开销，实现 Addcmul 算子的开源仓规范化开发与性能优化。
