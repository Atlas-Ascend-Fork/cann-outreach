# lessequal

提交团队: 电子科技大学
提交者: xhf_A2_2


## 算子实现介绍

使用 Ascend C Compare(LE) 和 Select 实现 float32/float16 同形逐元素比较。Tiling 按 32 字节输出边界分核，UB 每轮 256 元素，输入与 uint8 输出队列双缓冲，尾块使用 DataCopyPad。CANNJudge 提交 1626417，2/2 PASS，精度比例均为 100%。AI 协助：OpenAI Codex 根据官方模板协助实现及验证。
