# exercises

提交团队: 南京理工大学
提交者: 马斯克


## 算子实现介绍

Host 读取 negative_slope 并写入 tiling，按可用 AIV 核数切分连续 ND 输入。Kernel 分段搬运，在 FP32 下计算 LeakyReLU，FP16 输出在写回前转换。CANNJudge 1263263，两个测试点通过。
