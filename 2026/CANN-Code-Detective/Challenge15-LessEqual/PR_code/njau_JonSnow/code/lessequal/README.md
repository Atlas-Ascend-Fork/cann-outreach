# lessequal

提交团队: 南京农业大学
提交者: JonSnow


## 算子实现介绍

基于 Ascend C 实现 LessEqual 算子（y = x1 ≤ x2），支持 float32/float16 输入，输出 bool。host 侧按 dtype 设置 tilingKey，结合输入 shape 计算总元素数并下发给 kernel；kernel 侧用`Compare` 生成比较掩码，`Select` 在 1/0 之间取值，一次`Cast` 转为 uint8 输出，规避了 Atlas A2 不支持`Cast&lt;float, uint8_t&gt;` 的限制。

性能上以 DMA 次数为主要瓶颈：由每核 8 分块、24 次小块搬运收敛为每核单块大粒度搬运，核数经实测取 4 核（每核 16KB/输入），两测试点用时由 9.17/8.43μs 降至 4.89/4.58μs，输出错误占比 0.00%
