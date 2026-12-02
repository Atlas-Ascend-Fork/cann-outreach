# lessequal

提交团队: 闪捷信息科技有限公司
提交者: gcw_LxlU8H9L


## 算子实现介绍

Tiling策略：按元素总数切分到 4 个核（不超过平台 AIV 核数），blockFactor 为每核元素数并按 32 个元素向上取整（输入与 bool 输出的每核 GM 起始地址均 32B 对齐），尾核兜底剩余元素，核数多于所需时自动收缩；ubFactor 为单轮 UB 处理的元素数，上限 4096，并按 Compare 的 repeat 粒度（float 64 个 / float16 128 个）取整；workspace 为 0；空张量不做除法。float16 → tilingKey 0，float32 → tilingKey 1。
Kernel实现：x1、x2 两条 VECIN 输入队列 + uint8 的 VECOUT 输出队列，BUFFER_NUM=1，每核一次载入、一次搬出；每核数据超过 ubFactor 时串行分轮处理。Compute 用 Compare(CMPMODE::LE) 得到逐元素位掩码，Select（VSEL_TENSOR_SCALAR_MODE，取 1.0 / 0.0，结果写回 x1 缓冲）后 Cast 成 uint8。910B 没有 float→uint8 的向量转换，float 实例先降成 half 再转 uint8。Compare 的 count 向上取整到 repeat 粒度（不满一个 repeat 的尾部不会被计算），补齐 lane 预填 0，CopyOut 只写有效字节。语义：任一输入为 NaN → 0，-0 &lt;= +0 → 1，±inf 正常比较。CANNJudge 验证 PASS（float32 / float16，(8, 2048)）。
