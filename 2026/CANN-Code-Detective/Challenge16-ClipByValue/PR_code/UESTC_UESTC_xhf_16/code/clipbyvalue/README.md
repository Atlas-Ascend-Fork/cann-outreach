# clipbyvalue

提交团队: 电子科技大学
提交者: UESTC_xhf


## 算子实现介绍

实现 ClipByValue，三个同形状 float32/float16 输入逐元素执行 Min 和 Max，按 AIV 核数及 UB 容量分块，按实际长度搬运尾块。CANNJudge 1683337，2/2 PASS，错误占比 0.00%。AI 辅助：OpenAI Codex（GPT-6.2），用于实现、检查和调试。
