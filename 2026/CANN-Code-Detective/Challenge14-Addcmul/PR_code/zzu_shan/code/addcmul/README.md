# addcmul

提交团队: 郑州大学
提交者: shishanna


## 算子实现介绍

Addcmul 算子采用 Host 侧 Tiling 与 Kernel 侧多队列流水实现：Host 根据总元素数和 UB 容量按 32B 对齐块切分，结合每核最小计算量裁剪核数，并将余数块打散分配以保证多核负载均衡。Kernel 侧为 input、x1、x2 和输出 y 分别建立双缓冲队列，按 Tile 流水完成 x1*x2、乘标量 value 后再与 input 相加，并单独处理尾块。
