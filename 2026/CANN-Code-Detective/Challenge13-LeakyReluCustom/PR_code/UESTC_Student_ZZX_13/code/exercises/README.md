# exercises

提交团队: 电子科技大学
提交者: Student_ZZX


## 算子实现介绍

基于 Ascend C 实现 LeakyReLU：在 op_def 注册 negative_slope，Tiling 读取属性并下发至 Kernel；按 8 核与 UB tile 分块搬运，使用 Max、Min、Muls、Add 完成正负半轴计算。CANNJudge 2/2 通过。
