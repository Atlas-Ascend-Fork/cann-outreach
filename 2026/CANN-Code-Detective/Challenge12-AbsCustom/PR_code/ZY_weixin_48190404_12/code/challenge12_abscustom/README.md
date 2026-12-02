# challenge12_abscustom

提交团队: 个人开发者
提交者: weixin_48190404


## 算子实现介绍

Tiling策略：支持单核/多核均分。UB切分严格按 32B对齐，totalLength 与 ubFactor 均对齐到 BLOCK_SIZE 的整数倍。

Kernel流水：采用 Double Buffer（双缓冲）机制，按 ubFactor 循环执行 CopyIn → Compute → CopyOut，实现搬运与计算的流水并行。
