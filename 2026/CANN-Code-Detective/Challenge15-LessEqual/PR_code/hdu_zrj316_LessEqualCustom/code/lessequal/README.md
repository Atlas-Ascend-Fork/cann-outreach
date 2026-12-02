# lessequal

提交团队: 杭州电子科技大学
提交者: jsjvh


## 算子实现介绍

Kernel 中每个核按 blockIdx * blockFactor 定位自己的区间，分批执行 CopyIn → Compute → CopyOut，x1、x2 两路 VECIN 队列和 y 的 VECOUT 队列均为 BUFFER_NUM=2。Compute 先用 Compare(CMPMODE::LE) 得到位打包掩码，再用 Init 中 Duplicate 一次的常量 1 向量做 Select(VSEL_TENSOR_SCALAR_MODE)：掩码位为 1 处取 1，否则取标量 0；最后以 CAST_NONE 转成 uint8_t 写出，float 走 fp32→fp16→uint8 两跳，half 走 fp16→uint8 一跳。blockFactor、ubFactor 和尾块的 count 都按 256 元素对齐，满足向量指令对 256 字节整 repeat 的要求，多算的部分不搬出。
