# tanh

提交团队: 上海交通大学
提交者: JfanLiu


## 算子实现介绍

采用轮转 tile 调度：Host 下发固定 tile 数，Kernel 按 blockIdx/blockNum 领取任务，尾块由 DataCopyPad 精确搬运；计算使用 Ascend C 无共享临时区的 Tanh 向量接口，输入输出双缓冲。
