# clipbyvalue

提交团队: 电子科技大学
提交者: 徐海峰


## 算子实现介绍

支持 float16、float32。Host 按 AIV 和 UB 分块，Kernel 用三路双缓冲输入，通过 Min、Max 裁剪并复用输出缓冲。CANNJudge 1683399 2/2 PASS。AI 辅助：OpenAI Codex、GPT-6.2。
