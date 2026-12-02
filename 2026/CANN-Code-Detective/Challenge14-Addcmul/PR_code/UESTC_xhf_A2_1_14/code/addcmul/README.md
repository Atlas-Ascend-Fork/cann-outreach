# addcmul

提交团队: 电子科技大学
提交者: 徐海峰


## 算子实现介绍

实现 Addcmul 三输入双缓冲流水线，按核切分 GM，按 UB 容量设置 tile，value 属性通过 tiling 下发；float16 使用 float32 中间计算。同步更新 Host Tiling 和 Kernel UT。CANNJudge 提交 1378254：2/2 PASS，错误占比均 0.00%。AI 辅助：OpenAI Codex，GPT-6。
