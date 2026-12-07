# op_01_mul

提交团队: 北方工业大学
提交者: lfy200512


## 算子实现介绍

Ascend C 算子的核函数采用 Init → Process → CopyIn/Compute/CopyOut的标准三段式结构。整个算子分为 host 侧和 device 侧两部分。
