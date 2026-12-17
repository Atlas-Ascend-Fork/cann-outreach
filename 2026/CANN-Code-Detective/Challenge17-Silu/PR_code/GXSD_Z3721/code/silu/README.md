# silu

提交团队: GXSDKJ
提交者: gcw_g4GeJCEm


## 算子实现介绍

4核+AIV-only+静态UB+DataCopy；fp32 Muls(-1)-&gt;Exp-&gt;Adds(1)-&gt;Div；fp16先Cast到fp32再CAST_RINT；16K元素4核。
