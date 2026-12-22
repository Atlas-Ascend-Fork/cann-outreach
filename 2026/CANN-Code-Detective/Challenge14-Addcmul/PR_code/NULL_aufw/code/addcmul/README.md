# addcmul

提交团队: 个人
提交者: aufw


## 算子实现介绍

基于 Ascend C 的 Addcmul 实现，按输入长度选择核数，使用 512 元素分块；float16 使用 float32 中间计算。实现由 OpenAI Codex 协助生成，提交者负责最终审查。模板单元测试尚未更新及运行。
