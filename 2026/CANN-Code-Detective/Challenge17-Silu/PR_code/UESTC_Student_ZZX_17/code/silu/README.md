# silu

提交团队: 电子科技大学
提交者: Student_ZZX


## 算子实现介绍

基于 Ascend C 实现 SiLU。Host 按输入类型、32 字节对齐、AIV 核数与 UB 容量切分。Kernel 使用双缓冲完成搬入、Sigmoid、原位乘法和搬出，非对齐尾块按实际长度搬运。CANNJudge FP32/FP16 两个验证点均通过。
