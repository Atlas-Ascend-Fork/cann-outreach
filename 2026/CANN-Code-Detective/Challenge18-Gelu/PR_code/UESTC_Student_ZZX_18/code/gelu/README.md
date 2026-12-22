# gelu

提交团队: 电子科技大学
提交者: Student_ZZX


## 算子实现介绍

使用 Ascend C 实现 Gelu 的 tanh 近似。按 AIV 核数及 32 字节对齐切分输入，UB tile 上限 512，双缓冲搬运；FP16 转 FP32 中间计算并在输出时转换，常量向量重复复用。CANNJudge 2/2 通过，两个用例均为 0.00% 错误。
