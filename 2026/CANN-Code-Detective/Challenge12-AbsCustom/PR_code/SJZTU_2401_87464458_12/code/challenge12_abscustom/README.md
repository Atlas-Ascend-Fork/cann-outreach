# challenge12_abscustom

提交团队: 石家庄铁道大学
提交者: LRJ


## 算子实现介绍

【代码侦探Challenge12】石家庄铁道大学 - Abs 算子实现
基于官方初始模板独立补全 Abs Tiling 和核函数，支持 ND (8,2048) 的 float16/float32。按 8 核、每核 16 个 tile 切分，通过 CopyIn → AscendC::Abs → CopyOut 完成逐元素绝对值计算。CANNJudge 提交 1117001，2026/11/04 08:15:07，实际结果 Pass 2/2。AI 参与：Codex（GPT-6 系列），根据用户要求协助实现并实际评测。关联活动：https://gitcode.com/cann/cann-learning-hub/issues/935。
