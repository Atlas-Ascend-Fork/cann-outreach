/*
 * add_custom 算子 Kernel 侧实现（Ascend C）
 * 功能：z = x + y，逐元素加法
 * Shape: [N2, N1] 二维，dtype: float16，format: ND
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

constexpr int BUFFER_NUM = 2;             // 双缓冲
constexpr uint32_t BLOCK_LENGTH = 65536;  // 每个分块的元素个数

class KernelAddCustom {
 public:
  __aicore__ inline KernelAddCustom() {}
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum) {
    this->blockLength = totalLength / GetBlockNum();
    this->tileNum = tileNum;
    // 对齐到 32 字节（float16 每元素 2 字节，16 个元素对齐）
    this->tileDataNum = this->blockLength / tileNum;
    if (this->blockLength % tileNum != 0) {
      this->tileDataNum += 1;
    }
    // 向上按 16 元素对齐
    this->tileDataNum = (this->tileDataNum + 15) / 16 * 16;

    // 分配 Global 内存
    xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * GetBlockIdx(), this->blockLength);
    yGm.SetGlobalBuffer((__gm__ half *)y + this->blockLength * GetBlockIdx(), this->blockLength);
    zGm.SetGlobalBuffer((__gm__ half *)z + this->blockLength * GetBlockIdx(), this->blockLength);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(half));
    pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileDataNum * sizeof(half));
    pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileDataNum * sizeof(half));
  }

  __aicore__ inline void Process() {
    // 循环 tiling 次，每次处理一个 tile
    int32_t loopCount = this->tileNum;
    for (int32_t i = 0; i < loopCount; i++) {
      CopyIn(i);
      Compute(i);
      CopyOut(i);
    }
  }

 private:
  __aicore__ inline void CopyIn(int32_t progress) {
    LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
    LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
    DataCopy(xLocal, xGm[progress * this->tileDataNum], this->tileDataNum);
    DataCopy(yLocal, yGm[progress * this->tileDataNum], this->tileDataNum);
    inQueueX.EnQue(xLocal);
    inQueueY.EnQue(yLocal);
  }

  __aicore__ inline void Compute(int32_t progress) {
    LocalTensor<half> xLocal = inQueueX.DeQue<half>();
    LocalTensor<half> yLocal = inQueueY.DeQue<half>();
    LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

    Add(zLocal, xLocal, yLocal, this->tileDataNum);

    outQueueZ.EnQue<half>(zLocal);
    inQueueX.FreeTensor(xLocal);
    inQueueY.FreeTensor(yLocal);
  }

  __aicore__ inline void CopyOut(int32_t progress) {
    LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
    DataCopy(zGm[progress * this->tileDataNum], zLocal, this->tileDataNum);
    outQueueZ.FreeTensor(zLocal);
  }

 private:
  TPipe pipe;
  TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
  TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
  TQue<QuePosition::VECCALC, BUFFER_NUM> outQueueZ;
  GlobalTensor<half> xGm, yGm, zGm;
  uint32_t blockLength;  // 每个核心处理的数据长度
  uint32_t tileDataNum;  // 每个分块处理的数据长度
  uint32_t tileNum;      // 分块总数
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling) {
  GET_TILING_DATA(tilingData, tiling);
  KernelAddCustom op;
  op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
  op.Process();
}
