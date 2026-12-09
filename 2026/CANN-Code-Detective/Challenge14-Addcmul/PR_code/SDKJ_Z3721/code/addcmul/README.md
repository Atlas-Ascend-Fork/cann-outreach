# addcmul

提交团队: GXSDKJ
提交者: gcw_g4GeJCEm


## 算子实现介绍

三路 VECIN 队列 + value 标量由 tiling 下发；Mul/Mul/Add 复合；ubFactor 钳到 blockFactor，尾块 DataCopyPad 只写 currentNum；fp32/fp16 双实例。
