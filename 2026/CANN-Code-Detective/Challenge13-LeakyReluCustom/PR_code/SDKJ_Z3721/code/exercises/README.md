# exercises

提交团队: GXSDKJ
提交者: gcw_g4GeJCEm


## 算子实现介绍

fp32/fp16 分支对称实现（fp16 原生运算，不 Cast 往返）；负斜率属性经 tiling 下发；ubFactor 钳到 blockFactor；fp32-&gt;fp16 舍回 CAST_RINT。
