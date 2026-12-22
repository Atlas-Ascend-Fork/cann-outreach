# clipbyvalue

提交团队: 个人
提交者: aufw


## 算子实现介绍

逐元素计算 max(min(x, upper), lower)，按输入长度选择核数并以 512 元素分块；CANNJudge 两个测试点通过。实现由 OpenAI Codex 协助生成，提交者负责最终审查；模板单元测试尚未更新或运行。
