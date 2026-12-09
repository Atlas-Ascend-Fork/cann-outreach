# lessequal

提交团队: GXSDKJ
提交者: gcw_g4GeJCEm


## 算子实现介绍

Compare(LE)-&gt;Select(half 1/0)-&gt;Cast(uint8)；ubFactor 钳到 blockFactor，Compare/Select 按 256B repeat 对齐；尾块 DataCopyPad 0 填充只写 currentNum；fp32/fp16 双实例。
