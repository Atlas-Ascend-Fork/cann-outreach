#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class KernelAdd {
 public:
  __aicore__ inline KernelAdd() {}
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
  {
    this->blockLength = totalLength / GetBlockNum();
    this->tileNum = tileNum;
    this->tileDataNum = this->blockLength / tileNum;

    xGm.SetGlobalBuffer((__gm__ half *)x + GetBlockNum() * GetBlockIdx(), totalLength);
    yGm.SetGlobalBuffer((__gm__ half *)y + GetBlockNum() * GetBlockIdx(), totalLength);
    zGm.SetGlobalBuffer((__gm__ half *)z + GetBlockNum() * GetBlockIdx(), totalLength);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, tileDataNum * sizeof(half));
    pipe.InitBuffer(inQueueY, BUFFER_NUM, tileDataNum * sizeof(half));
    pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileDataNum * sizeof(half));
  }

  __aicore__ inline void Process()
  {
    int32_t loopCount = tileNum;
    for (int32_t i = 0; i < loopCount; i++) {
      CopyIn(i);
      Compute(i);
      CopyOut(i);
    }
  }

 private:
  __aicore__ inline void CopyIn(int32_t progress)
  {
    LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
    LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
    DataCopy(xLocal, xGm[progress * tileDataNum], tileDataNum);
    DataCopy(yLocal, yGm[progress * tileDataNum], tileDataNum);
    inQueueX.EnQue(xLocal);
    inQueueY.EnQue(yLocal);
  }

  __aicore__ inline void Compute(int32_t progress)
  {
    LocalTensor<half> xLocal = inQueueX.DeQue<half>();
    LocalTensor<half> yLocal = inQueueY.DeQue<half>();
    LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

    Add(zLocal, xLocal, yLocal, tileDataNum);

    outQueueZ.EnQue<half>(zLocal);
    inQueueX.FreeTensor(xLocal);
    inQueueY.FreeTensor(yLocal);
  }

  __aicore__ inline void CopyOut(int32_t progress)
  {
    LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
    DataCopy(zGm[progress * tileDataNum], zLocal, tileDataNum);
    outQueueZ.FreeTensor(zLocal);
  }

 private:
  TPipe pipe;
  TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
  TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
  GlobalTensor<half> xGm, yGm, zGm;
  uint32_t blockLength = 0;
  uint32_t tileNum = 0;
  uint32_t tileDataNum = 0;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
  GET_TILING_DATA(tilingData, tiling);
  KernelAdd op;
  op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
  if (TILING_KEY_IS(1)) {
    op.Process();
  }
}
