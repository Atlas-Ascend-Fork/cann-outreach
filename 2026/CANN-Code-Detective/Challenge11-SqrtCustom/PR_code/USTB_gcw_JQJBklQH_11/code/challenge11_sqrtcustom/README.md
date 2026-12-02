# challenge11_sqrtcustom

提交团队: 北京科技大学
提交者: gcw_JQJBklQH


## 算子实现介绍

本算子基于赛题模板（Challenge11-SqrtCustom，ID 2175）实现 y = √x 逐元素平方根，面向 Ascend910B（AIV/VectorCore）、CANN 9.0.0，支持 float32/float16、ND 格式、任意 shape（赛题验证形状 (8, 2048)）。整体遵循开源仓规范化分层：op_host 负责 Tiling 决策，op_kernel 按模板实例化双 dtype 计算核，host 与 kernel 之间仅通过 24 字节的 SqrtTilingData{totalNum, blockFactor, ubFactor} 传递切分契约。
