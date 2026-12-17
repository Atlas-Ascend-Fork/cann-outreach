# gelu

提交团队: 中国科学技术大学
提交者: 周嘉煊


## 算子实现介绍

基于 Ascend C 实现 Gelu（tanh 近似）算子：op_host 计算 totalNum/blockFactor/ubFactor，按 32B 对齐切分并控制 UB 预算，根据输入 dtype 选择 tilingKey（float16 走 MODE_0，float32 走 MODE_1）；op_kernel 采用 TPipe 双缓冲队列，将 ubFactor 按 BUFFER_NUM 再切分为 stepLength，单步内复用 1 个临时 Tensor 完成 x^3、多项式、Tanh 及乘加链式计算，支持 float32/float16，尾块使用 DataCopyPad 处理。
