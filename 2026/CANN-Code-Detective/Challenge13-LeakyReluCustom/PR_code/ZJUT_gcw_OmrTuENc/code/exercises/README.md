# exercises

提交团队: 浙江工业大学
提交者: gcw_0mrTuENc


## 算子实现介绍

基于 Ascend C 实现 LeakyReLU，Tiling 下发 negative_slope 属性，Kernel 以双缓冲流水和 Max/Min/Mul/Add 复合计算完成，支持 FP32/FP16。
