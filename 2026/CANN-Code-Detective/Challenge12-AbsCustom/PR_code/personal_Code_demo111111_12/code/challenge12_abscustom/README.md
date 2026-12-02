# challenge12_abscustom

提交团队: 个人开发者
提交者: Code_demo111111


## 算子实现介绍

本算子基于 Ascend C 编程模型实现，核心设计遵循 32B 对齐 原则，确保搬运与计算效率：

Tiling 策略：

32B 对齐：totalLength、分核长度（blockFactor）以及 UB 切分长度（ubFactor）均需向上/向下对齐到 BLOCK_SIZE（32 Bytes）的整数倍。

UB 切分：结合双缓冲（BUFFER_NUM=2）机制，根据平台 UB 实际大小，计算并下发对齐后的最大 ubFactor。

分核：将总数据量均分至各核，尾核根据剩余量自动截断，防止越界。

Kernel 实现：

流水线设计：使用 TPipe / TQue 构建 Double Buffer。Process 中按 ubFactor 切块循环，依次执行 CopyIn（搬运）-&gt; Compute（调用 AscendC::Abs 计算）-&gt; CopyOut（回写），实现搬运与计算的流水并行。
