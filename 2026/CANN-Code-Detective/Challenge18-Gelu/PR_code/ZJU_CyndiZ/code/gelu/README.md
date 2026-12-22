# gelu

提交团队: 浙江大学
提交者: CyndiZ


## 算子实现介绍

Gelu tanh 近似：单核按 1024 元素分块，float32 中间计算，支持 float16 和 float32。CANNJudge 提交 2010883，2/2 Pass。
