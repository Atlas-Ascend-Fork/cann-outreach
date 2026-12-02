# lessequal

提交团队: 首都经济贸易大学密云分校
提交者: ZHANGYUEJIAN


## 算子实现介绍

基于 Ascend C 实现 LessEqual 逐元素比较算子：Tiling 侧按 128 元素（256B）粒度切块并均分到 AIV 核，下发 totalNum/blockFactor/ubFactor；Kernel 侧 DataCopyPad 处理非 32B 对齐尾块，Compare(CMPMODE::LE) 生成掩码后用 Select 取 0/1，float 版本经 float→half→uint8 两步 CAST_RINT 转为 bool，输出队列按 1 字节/元素分配，多核 + UB 双缓冲搬运。已通过 CANNJudge 验证集。
