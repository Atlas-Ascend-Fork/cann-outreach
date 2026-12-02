# lessequal

提交团队: 哈尔滨工业大学（深圳）
提交者: 徐梓源


## 算子实现介绍

基于 Ascend C 开源仓规范完成 LessEqual 比较算子（y = (x1 &lt;= x2)）在 Ascend 910B 上的开发与验证。输入 x1、x2 为 float32/float16（ND，形状 (8, 2048)），输出 y 为 bool（uint8，1 字节/元素）。Host 侧通过 ASCENDC_TPL_SEL_PARAM 实现按输入类型分派模板实例并配置 8 核切分与 tileNum=8；Kernel 侧采用 BUFFER_NUM=2 双缓冲三段式流水，输出队列按 uint8 分配，结合三块 VECCALC 临时 TBuf（mask/true/false），通过 Compare(CMPMODE::LE) + Select(SELMODE::VSEL_TENSOR_TENSOR_MODE) + Cast 数据通路实现逐元素比较并输出 bool 掩码。
