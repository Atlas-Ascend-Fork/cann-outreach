# 电子科技大学 · Gelu

- 提交者：徐海峰（xhf_A2_1），学生，电子科技大学（UESTC）。
- 算子：基于 Ascend C 实现 GELU tanh 近似，支持 ND 格式的 (8, 2048) float16 和 float32。
- 实现：按 AIV 数量和 UB 容量分块，双缓冲处理；两块 float32 临时张量交替复用，最后按输入数据类型输出。
- 验证：[CANNJudge 提交 2036947](https://cannjudge.cn/cann_code_detective/challenge18-gelu/gelu/submission/6b24fca385ad43bbe05ced9e) 两个测试点均通过，耗时约 12.26 和 11.68 µs。
- AI 协作：OpenAI Codex（GPT-6）协助实现和验证。
