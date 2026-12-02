# lessequal

提交团队: 奶龙
提交者: Nailong


## 算子实现介绍

基于 Ascend C 多核向量化实现 LessEqual 逐元素比较算子：支持 fp16/fp32/int32 及 NumPy 广播语义，输出 bool 张量，DataCopyPad 处理非对齐尾块，CANNJudge 评测 Pass。
