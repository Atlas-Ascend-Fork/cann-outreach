# lessequal

提交团队: 个人开发者
提交者: 赵开心


## 算子实现介绍

【代码侦探Challenge15】个人开发者参与。补全 LessEqual 算子的形状推导、Tiling 和 Ascend C 核函数；float16/float32 使用原始输入精度进行 Compare(CMPMODE::LE)，由 Select 选择 half 类型 1/0 后 Cast 为 uint8_t bool 输出。最多启用 8 个 AIV 核，每核按 256 元素边界切分，每块 UB 处理最多 1024 元素；双输入队列及输出队列使用双缓冲，输出按每元素 1 字节分配，复用 mask/true/false 三块临时 Tensor。CANNJudge 提交 1522504：2/2 测试点 PASS，错误占比均为 0%。
