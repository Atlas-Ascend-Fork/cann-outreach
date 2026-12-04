# op_04_square

提交团队: 中国电信广东公司
提交者: HZR


## 算子实现介绍

实现内容

  op_kernel/square.h

  - Init：GetBlockIdx()*blockFactor 切 GM，尾核 blockLength_ = totalNum -
  blockFactor*blockIdx；TQue 双缓冲 × ubFactor。
  - CopyIn/CopyOut：DataCopyPad + DataCopyExtParams（尾块非对齐安全）。
  - Compute：Mul(yLocal, xLocal, xLocal, currentNum)，即 src0/src1 同址连乘
  y=x*x。
  - Process：CopyIn → Compute → CopyOut 流水，尾块动态 currentNum。

  op_host/square_tiling.cpp

  - shape/dtype 读 GetInputShape(0)、GetInputDesc(0)，fp16 按 2B、fp32 按 4B。
  - 多核：每核至少 4KB → usedCoreNum=min(ceil(totalNum*dtypeBits/32768),
  coreNum)；blockFactor=CeilAlign(CeilDiv(total,usedCore),512)；blockNum=CeilDiv(t
  otal,blockFactor)；SetBlockDim(blockNum)。
  - UB：1 输入+1 输出×双缓冲=4 份，ubFactor=FloorAlign(ubSize/(4*dtypeSize),

  - shape/dtype 读 GetInputShape(0)、GetInputDesc(0)，fp16 按 2B、fp32 按 4B。
  - 多核：每核至少 4KB → usedCoreNum=min(ceil(totalNum*dtypeBits/32768), coreNum)；blockFactor=CeilAlign(CeilDiv
  (total,usedCore),512)；blockNum=CeilDiv(total,blockFactor)；SetBlockDim(blockNum)。
  - UB：1 输入+1 输出×双缓冲=4 份，ubFactor=FloorAlign(ubSize/(4*dtypeSize), 256/dtypeSize)。
  - tilingKey 分派原样保留（fp16→MODE_0，fp32→MODE_1）。
