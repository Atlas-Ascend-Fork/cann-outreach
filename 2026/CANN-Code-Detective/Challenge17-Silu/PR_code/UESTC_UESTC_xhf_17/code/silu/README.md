# silu

提交团队: 电子科技大学
提交者: UESTC_xhf


## 算子实现介绍

在 Ascend C 中实现 y = x × sigmoid(x)，支持 float32 和 float16。按 AIV 核数和 UB 容量分块，通过 DataCopyPad 搬运尾块，输出 Tensor 复用为 Sigmoid 中间结果。CANNJudge 1860422 两项均 PASS。编写与验证过程使用 OpenAI Codex（GPT-6）辅助。
