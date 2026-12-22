# gelu

提交团队: 个人
提交者: szdaniel


## 算子实现介绍

使用 tanh 近似公式分块计算 Gelu，float32 中间运算；CANNJudge 两个测试点通过。实现由 OpenAI Codex 协助生成，提交者负责最终审查；模板单元测试及 Tanh 临时空间边界尚未验证。
