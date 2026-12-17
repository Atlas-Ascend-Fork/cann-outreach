# addcmul

提交团队: 浙江工业大学
提交者: m0_64384878


## 算子实现介绍

本算子实现 y = input + value * x1 * x2，支持 float32 / float16 输入。Host 侧 Tiling 按 dtype 选择模板分支，从属性读取标量 value 并经 tilingData 下发，计算总元素数、每核处理长度与分块大小后配置核数。Kernel 侧三条 VECIN 队列并行 CopyIn，用 Duplicate 构造 value 向量，经 Mul、Mul、Add 完成"缩放乘积再累加"的复合计算；尾块采用 DataCopyPad 处理非 32B 对齐，保证边界安全。
