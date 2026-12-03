# op_04_square

提交团队: 中国电信股份有限公司研究院
提交者: gaoxiangkevin


## 算子实现介绍

优化点清单

  1. Tiling 重构（op_host/square_tiling.cpp:94-120）
  - 32B 对齐：alignNum = 32 / sizeof(T)（fp32=8 元素、fp16=16 元素），blockFactor 按 32B
  向上对齐，DMA 不再出现部分 32B 块。
  - 用足核数：usedCoreNum = min(coreNum, CeilDiv(totalNum, alignNum))，对齐后反推 usedCoreNum =
  CeilDiv(totalNum, blockFactor)，去掉了原 4KB/核阈值与 512 元素粗对齐导致的减核。
  - ubFactor 取 UB 预算最大值：ubFactor = FloorAlign(ubSize/(2队列×双缓冲×typeSize), alignNum)；单次
  count 式 Mul 支持大 count，不做额外步长上限；若本核数据可一次覆盖则 min 到 blockFactor，只保留 1
  次循环/DMA 对。
  - SetBlockDim(usedCoreNum)；tilingKey 分派未改（half/bf16→0，float→1）。

  2. Kernel 快路径（op_kernel/square.h:80-131）
  - 32B 对齐主块走 DataCopy（无 padding 元数据计算开销），仅非对齐尾块走 DataCopyPad。
  - Mul(yLocal, xLocal, xLocal, count) 同址连乘，源操作数复用 xLocal，无额外源 buffer。
  - 保持 TQue 双缓冲（BUFFER_NUM=2）+ 独立 in/out 队列，MTE2/V/MTE3 可流水重叠。
