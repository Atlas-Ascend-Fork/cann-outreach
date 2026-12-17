# clipbyvalue

提交团队: 福州大学
提交者: 韩化勇


## 算子实现介绍

ClipByValue 支持形状为 [8, 2048] 的 FP16 和 FP32 ND 张量，按元素执行 y = max(min(x, clip_value_max), clip_value_min)。Host 校验输入输出规格，结合可用 AIV 核数和 UB 容量选择执行路径。固定路径使用 FP16 4 核、FP32 8 核，每核处理一个数据块。资源不足时走通用分块路径。
固定路径为三个输入和一个输出分配四块独立、对齐的 UB 区域，通过 MTE2→V 和 V→MTE3 两组硬件事件同步搬入、计算和写回，减少队列管理开销。Min 将结果写入 VECOUT，Max 在同一输出缓冲区原地更新后写回 GM。
