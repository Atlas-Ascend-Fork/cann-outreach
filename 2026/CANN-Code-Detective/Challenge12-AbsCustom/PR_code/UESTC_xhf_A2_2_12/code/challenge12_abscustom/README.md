# challenge12_abscustom

提交团队: 电子科技大学
提交者: xhf_A2_2


## 算子实现介绍

实现逐元素绝对值，支持 float32 和 float16。按输入形状和设备核数进行 32 字节对齐的分核，根据 UB 容量切分数据，尾块通过 DataCopyPad 处理。CANNJudge 验证 2/2 通过。
