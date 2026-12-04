# addrmsnormqwen3_debug

提交团队: 上海大学
提交者: xyh


## 算子实现介绍

实现 BF16 残差加与 RMSNorm 融合。保留未舍入的 FP32 残差计算逐行均方根倒数，按输出类型写回 y、rstd 和 x，支持非对齐末维。
