# addcmul

提交团队: 电子科技大学
提交者: UESTC_xhf


## 算子实现介绍

【代码侦探Challenge14】电子科技大学 - UESTC_xhf - Addcmul
实现 input + value * x1 * x2，支持 float16/float32、三输入双缓冲、多核切分及尾块安全搬运。value 从属性传入 Tiling；half 使用 float32 中间计算。CANNJudge 提交 1379211：2/2 PASS，错误占比 0.00%。
AI 辅助声明：本提交使用 OpenAI Codex（GPT-6）辅助实现、检查与调试，已在 CANNJudge 验证；未复制其他参赛者 PR。
