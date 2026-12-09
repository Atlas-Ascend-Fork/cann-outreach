# clipbyvalue

提交团队: GXSDKJ
提交者: gcw_g4GeJCEm


## 算子实现介绍

三输入逐元素 clamp；Min/Max + Compare/Select 按 256B repeat 对齐；ubFactor 钳到 blockFactor；fp32-&gt;fp16 舍回 CAST_RINT；尾块 DataCopyPad 只写 currentNum。
