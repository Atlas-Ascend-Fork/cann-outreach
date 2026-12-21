# op_01_sub

提交团队: 浙江工业大学
提交者: 2402_89346991


## 算子实现介绍

本算子采用 Ascend C Kernel 直调方式，实现 z = x - y，支持形状为 (8, 2048) 的 float16 和 float32 张量。run_kernel 从 info_x.tensors[0] 读取形状和数据类型，将 16384 个元素划分为 128 个数据块，按可用核数均衡分配。每个核通过 TPipe 和 TQue 管理双缓冲，依次执行 CopyIn、Compute 和 CopyOut：先用 DataCopy 搬入输入数据，再调用 AscendC::Sub 逐元素相减，最后将结果写回输出张量 z。该实现已通过平台验证集。
