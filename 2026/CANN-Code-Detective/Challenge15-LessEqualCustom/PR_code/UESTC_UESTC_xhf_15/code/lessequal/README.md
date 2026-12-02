# lessequal

提交团队: 电子科技大学
提交者: UESTC_xhf


## 算子实现介绍

LessEqual 对两个同形状 float16/float32 张量逐元素做 &lt;= 比较，以 uint8 字节存放 bool 结果。按 AIV 核数和 UB 容量切分，Compare + Select 后做类型转换。CANNJudge 1626420，2/2 PASS、错误占比 0.00%。AI 辅助：OpenAI Codex（GPT-6.2），用于实现、检查和调试。
