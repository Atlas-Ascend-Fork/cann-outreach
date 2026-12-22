# silu

提交团队: 个人开发者
提交者: 汤彪龙


## 算子实现介绍

【代码侦探Challenge17】SiLU 算子实现：y=x*sigmoid(x)。op_host Tiling 设置 totalNum=16384、blockFactor=2048、ubFactor=512、SetBlockDim(8)；op_kernel 单输入队列 CopyIn，Compute 用 Sigmoid 后 Mul（y 复用为中间结果），CopyOut 写回。规格 (8,2048) float32/float16，CANNJudge 验证集 PASS（2/2）。
