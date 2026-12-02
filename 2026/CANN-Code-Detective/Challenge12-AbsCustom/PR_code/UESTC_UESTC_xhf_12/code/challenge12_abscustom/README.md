# challenge12_abscustom

提交团队: 电子科技大学
提交者: UESTC_xhf


## 算子实现介绍

基于官方 Abs 模板及本人第十一期的多核分块方法，实现 float16/float32 逐元素绝对值：32B 对齐、多核切分、UB 双缓冲与 DataCopyPad 尾块处理。CANNJudge 1206311：2/2 Pass，错误占比 0.00%。AI 辅助：OpenAI Codex GPT-6。
