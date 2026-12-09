# clipbyvalue

提交团队: 闪捷信息科技有限公司
提交者: gcw_LxlU8H9L


## 算子实现介绍

三输入逐元素裁剪 y = max(min(x, clip_value_max), clip_value_min)。单缓冲精简实现：三条输入各一次 DataCopy 整段载入（尾部非 32B 时用 DataCopyPad），Min 原地、Max 原地，结果复用输入缓冲直接搬出；全程只 3 次 InitBuffer、不用队列，大 shape 走同一套代码的顺序分块兜底。Tiling：核数由常量限制最多 4 个、按 32B 对齐均分，ubFactor = min(blockFactor, 4096)。真机（910B3）fp32/fp16 × 9 种长度数值全对。
