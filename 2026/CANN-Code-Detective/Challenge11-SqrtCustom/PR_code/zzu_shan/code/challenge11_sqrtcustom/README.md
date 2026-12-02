# challenge11_sqrtcustom

提交团队: 郑州大学
提交者: shishanna


## 算子实现介绍

采用 Block 级多核并行 + UB 级循环分块 的 Tiling 策略，根据输入数据量、AI Core 数量及 UB 容量计算 `blockFactor`、`blockDim` 和 `ubFactor`，实现任务均衡划分与数据对齐。Kernel 侧采用双缓冲队列，按照 CopyIn、Compute、CopyOut 流程执行逐元素平方根计算，以提高数据搬运与计算效率。
