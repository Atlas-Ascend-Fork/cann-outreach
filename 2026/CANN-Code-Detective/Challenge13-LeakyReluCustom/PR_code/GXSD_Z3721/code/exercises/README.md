# exercises

提交团队: GXSDKJ
提交者: gcw_g4GeJCEm


## 算子实现介绍

4核+AIV-only+Muls/Max；16K元素4核，blockFactor 32B对齐；fp16先Cast到fp32计算再CAST_RINT舍回。
