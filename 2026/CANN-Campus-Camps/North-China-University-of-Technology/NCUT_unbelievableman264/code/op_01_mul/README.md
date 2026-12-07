# op_01_mul

提交团队: 北方工业大学
提交者: unbelievableman


## 算子实现介绍

基于Ascend C矢量编程范式实现mul算子：4核并行，单核一次性搬运全部数据（16KB大块DMA），TBuf裸缓冲+SetFlag/WaitFlag硬同步替代队列，消除队列簿记与小块DMA开销
