# lessequal

提交团队: 北京信息科技大学
提交者: Jing Huang


## 算子实现介绍

基于 Ascend C 实现 LessEqual（y = x1 &lt;= x2）算子：op_host 侧按输入 dtype（float16/float32）选择模板 tilingKey，结合平台 AIV 核数与 UB 容量完成 256 元素对齐的多核切分并启用双缓冲（BUFFER_NUM=2）；op_kernel 侧采用异构输出队列（uint8_t，1 字节/元素），通过 Compare(CMPMODE::LE) + Select(VSEL_TENSOR_TENSOR_MODE) + Duplicate（三块 TBuf 临时缓存）完成比较与选择，float 分支采用 float-&gt;half-&gt;uint8_t 两步 Cast、half 分支单步 Cast 输出 bool 掩码，同时支持非对齐尾块安全拷贝。
