# op_01_sub

提交团队: 杭州电子科技大学信息工程学院
提交者: 陈玺祯


## 算子实现介绍

基于 Ascend C 直接调用实现向量减法 z = x - y，支持 float32/float16。多核按 32B 对齐切分，tile 大小 8192 元素，GM 到 UB 使用 DataCopyPad，调用 Sub 计算后写回 GM。
