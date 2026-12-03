# op_03_relu

提交团队: 中国电信股份有限公司研究院
提交者: gaoxiangkevin


## 算子实现介绍

实现内容

  op_host/relu_tiling.cpp
  - totalNum：由 GetInputShape(0)-&gt;GetStorageShape() 逐维求积（标量视为 1）。
  - blockFactor：CeilAlign(CeilDiv(totalNum, coreNum), alignNum)，alignNum = 32B / typeSize，保证每核
  GM 基址 32B 对齐。
  - usedCoreNum = CeilDiv(totalNum, blockFactor) → context-&gt;SetBlockDim(usedCoreNum)；空张量按 1
  核兜底。
  - ubFactor：FloorAlign(ubSize / (QUEUE_NUM * DOUBLE_BUFFER_NUM * typeSize),
  alignNum)，即输入/输出队列各双缓冲，UB 用满。
  - 按 dtype 取 typeSize（fp16=2，fp32=4），tilingKey 逻辑未改。

  op_kernel/relu.h
  - Init：按 GetBlockIdx()*blockFactor 定位本核数据，blockLength_ = min(blockFactor,
  totalNum-offset)，设置 GM buffer 并双缓冲 InitBuffer。
  - CopyIn/CopyOut：使用 DataCopyPad（DataCopyExtParams，blockCount=1），天然支持尾块非 32B 对齐。
  - Compute：Maxs(yLocal, xLocal, static_cast&lt;T&gt;(0), currentNum)，即 y = max(x, 0)。
  - Process：按 ubLength_ 分块循环，尾块 currentNum 取剩余长度。
