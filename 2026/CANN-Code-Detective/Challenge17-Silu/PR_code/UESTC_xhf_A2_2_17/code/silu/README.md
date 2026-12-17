# silu

提交团队: 电子科技大学
提交者: xhf_A2_2


## 算子实现介绍

按官方 SiLU 模板实现 float16/float32 通用按元素计算。Tiling 按 32B 对齐分核和分块，尾块按有效元素搬运；核函数将 Sigmoid 结果存入输出张量，再原地执行 Mul。CANNJudge 提交 1855307，2/2 测试点通过。使用 Codex 辅助实现和验证。
