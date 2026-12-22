# gelu

提交团队: 个人开发者
提交者: 汤彪龙


## 算子实现介绍

【代码侦探Challenge18】Gelu 算子：(8,2048) float32/float16，Tiling totalNum=16384 blockFactor=2048 ubFactor=512 BlockDim=8，核函数单输入单输出队列 CopyIn→AscendC::Gelu→CopyOut，tanh 近似。
