# silu

提交团队: 浙江工业大学
提交者: gcw_0mrTuENc


## 算子实现介绍

基于 Ascend C 编程语言进行开源仓规范化算子开发，在昇腾 NPU 硬件上实现 SiLU激活算子。SiLU 是 YOLO 系列与 Transformer 中的常用激活函数。本题回到单输入结构，核心是 Sigmoid + Mul 的两步复合，以及输出 Tensor 复用为中间结果的技巧。
