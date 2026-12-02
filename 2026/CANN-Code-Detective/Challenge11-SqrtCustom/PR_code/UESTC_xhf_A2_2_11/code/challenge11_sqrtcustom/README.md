# challenge11_sqrtcustom

提交团队: 电子科技大学
提交者: xhf_A2_2


## 算子实现介绍

基于 Ascend C 实现逐元素 Sqrt，支持 float32/float16。Host 根据输入类型和 AIV 核数划分 32B 对齐的数据块，预留 8KiB UB 后按输入输出双缓冲计算每轮容量；Kernel 实现 GM→UB 搬入、AscendC::Sqrt、UB→GM 搬出及尾块 DataCopyPad。CANNJudge 提交 1071864，4/4 PASS，输出错误占比均为 0.00%。
