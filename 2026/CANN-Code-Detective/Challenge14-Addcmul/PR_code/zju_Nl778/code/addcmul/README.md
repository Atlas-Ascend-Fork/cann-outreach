# addcmul

提交团队: 奶龙
提交者: Nailong


## 算子实现介绍

基于 Ascend C 多核向量化实现 Addcmul 融合算子：支持 value 属性下发与 fp16/fp32 双模式（fp16 采用 FP32 中间高精度计算），DataCopyPad 安全处理任意尾块，CANNJudge 评测 Pass。
