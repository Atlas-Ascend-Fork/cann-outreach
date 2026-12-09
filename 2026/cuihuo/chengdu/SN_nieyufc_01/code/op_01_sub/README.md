# op_01_sub

提交团队: 四川蜀宁科技有限公司
提交者: nieyufc


## 算子实现介绍

基于昇腾 Ascend C 实现 Sub 减法算子，支持 FP16、FP32 数据类型，采用多核并行切分与 TPipe、TQue 流水线机制，通过 DataCopy 完成数据搬运，使用 AscendC::Sub 实现逐元素减法计算（z = x - y）。按照 32B 对齐进行分块处理，提高计算效率。已在昇腾 NPU 上完成测试，测试结果 PASSED，mismatched=0/16384。
