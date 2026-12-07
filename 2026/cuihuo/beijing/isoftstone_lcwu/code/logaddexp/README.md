# logaddexp

提交团队: 软通动力技术服务有限公司
提交者: 吴利超


## 算子实现介绍

Logaddexp 算子基于 Ascend C 实现，采用数值稳定公式并通过双输入队列、输出队列和多核 tiling 完成逐元素并行计算。Kernel 按 blockFactor/ubFactor 切分数据，整块使用 DataCopy、尾块使用 DataCopyPad 保证非对齐 shape 正确，同时利用 double buffer 和 UB 内原地复用降低搬运与内存开销。
