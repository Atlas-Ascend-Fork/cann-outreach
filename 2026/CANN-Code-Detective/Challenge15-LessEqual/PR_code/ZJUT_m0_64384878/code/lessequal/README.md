# lessequal

提交团队: 浙江工业大学
提交者: m0_64384878


## 算子实现介绍

本算子实现逐元素比较 y = (x1 &lt;= x2)，输出 bool 掩码（uint8，1 字节/元素）。Host 侧 Tiling 按输入 dtype 选择模板分支（float16 / float32），计算总元素数、每核处理长度与 UB 分块大小并配置核数；Kernel 侧双输入队列 CopyIn 后，用 Compare(LE) 生成位掩码，Duplicate 构造 1/0 向量，Select 按掩码选择，再经 Cast(half→uint8) 写出 bool 结果。尾块采用 DataCopyPad 处理非 32B 对齐，输出队列按 1 字节/元素分配，保证边界安全。
