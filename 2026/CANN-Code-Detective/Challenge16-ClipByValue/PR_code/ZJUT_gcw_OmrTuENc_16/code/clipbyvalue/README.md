# clipbyvalue

提交团队: 浙江工业大学
提交者: gcw_0mrTuENc


## 算子实现介绍

基于 Ascend C 编程语言进行开源仓规范化算子开发，在昇腾 NPU 硬件上实现 ClipByValue 数值裁剪算子。ClipByValue 广泛用于梯度裁剪与数值稳定性处理。本题沿用三输入结构（同挑战 14 的三队列编排），并复用挑战 13 的 Max/Min 指令完成两次裁剪，无需属性与临时 Tensor。
