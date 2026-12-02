# exercises

提交团队: 奶龙
提交者: Nailong


## 算子实现介绍

基于 Ascend C 多核向量化实现 LeakyRelu 算子：op_def 注册 negative_slope 属性经 TilingData 下发，fp16 路径采用 FP32 中间精度计算保证 &lt;=0.5 ULP 精度，DataCopyPad 处理非对齐尾块，CANNJudge 评测 Pass。
