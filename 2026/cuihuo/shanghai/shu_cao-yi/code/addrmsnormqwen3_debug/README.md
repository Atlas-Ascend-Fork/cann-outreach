# addrmsnormqwen3_debug

提交团队: 上海大学
提交者: fengmangya


## 算子实现介绍

本算子基于 Ascend C 实现，按行分核，将残差相加与 RMSNorm 融合在一个 kernel 中。两个 BF16 输入先转为 FP32 并相加得到残差 `s`，再沿最后一维计算 `rstd = 1 / sqrt(mean(s²) + epsilon)`。归一化始终使用未舍入的 `s`，最终依次输出 BF16 的 `y = (s × rstd) × gamma`、FP32 的 `rstd` 和 BF16 的残差 `x`。
