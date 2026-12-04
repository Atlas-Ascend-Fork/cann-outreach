# quantbmmv3p

提交团队: 上海大学
提交者: xyh


## 算子实现介绍

实现 W8A8 动态量化批量矩阵乘。INT8 点积累加到 INT32，转换成 FP32 后依次乘按列的 scale 和按行的 pertoken_scale，输出 FP16，支持批维广播与转置。
