# op_01_sub

提交团队: 中国计量大学
提交者: 2503_93900652


## 算子实现介绍

基于 Ascend C 直接调用实现向量减法 z = x - y，支持 float32/float16。多核按 32B 对齐切分，tile 大小 8192 元素，GM 到 UB 使用 DataCopyPad，调用 Sub 计算后写回 GM。
