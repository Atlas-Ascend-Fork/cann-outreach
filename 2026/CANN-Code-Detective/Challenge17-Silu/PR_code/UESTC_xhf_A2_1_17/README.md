# 电子科技大学 · SiLU

- 提交者：徐海峰（xhf_A2_1），学生，电子科技大学（UESTC）
- 算子：Ascend C SiLU，支持 ND 格式的 `(8, 2048)` float16 和 float32。
- 实现：Host 根据 AIV 核数和 UB 容量分块，Kernel 双缓冲搬运并使用 Sigmoid 和 Mul，复用输出缓冲。
- 验证：[CANNJudge 提交 1855323](https://cannjudge.cn/cann_code_detective/challenge17-silu/silu/submission/6b18b3ab85ad43bbe05282d7) 通过全部两个测试点，耗时约 11.83 和 11.87 µs。
- AI 协作：OpenAI Codex 协助编写实现、核对评测结果和准备提交。
