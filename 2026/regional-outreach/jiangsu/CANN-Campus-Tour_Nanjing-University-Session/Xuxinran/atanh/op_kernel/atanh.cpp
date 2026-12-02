#include "atanh_tiling.h"

#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 双缓冲

class KernelAtanh {
 public:
  __aicore__ inline KernelAtanh() {}

  // 初始化：拷入 tiling 数据并初始化 GM -> VEC 搬运队列
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const optiling::AtanhTilingData &tiling) {
    totalLength = tiling.totalLength();
    blockDim = tiling.blockDim();
    blockLength = tiling.blockLength();
    tileNum = tiling.tileNum();
    tileLength = tiling.tileLength();
    lastTileLength = tiling.lastTileLength();

    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), totalLength);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), totalLength);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
  }

  // 主流程：每个 Core 处理自己负责的 blockLength 个元素
  __aicore__ inline void Process() {
    int32_t loopCount = tileNum;
    for (int32_t i = 0; i < loopCount; ++i) {
      CopyIn(i);
      Compute(i);
      CopyOut(i);
    }
  }

 private:
  __aicore__ inline void CopyIn(int32_t progress) {
    LocalTensor<half> xLocal = inQueue.AllocTensor<half>();
    uint32_t length = (progress == tileNum - 1) ? lastTileLength : tileLength;
    DataCopy(xLocal, xGm[progress * tileLength], length * sizeof(half));
    inQueue.EnQue(xLocal);
  }

  __aicore__ inline void Compute(int32_t progress) {
    LocalTensor<half> xLocal = inQueue.DeQue<half>();
    LocalTensor<half> yLocal = outQueue.AllocTensor<half>();
    uint32_t length = (progress == tileNum - 1) ? lastTileLength : tileLength;
    // AscendC 高阶 API：y = atanh(x)
    Atanh(yLocal, xLocal, length);
    outQueue.EnQue<half>(yLocal);
    inQueue.FreeTensor(xLocal);
  }

  __aicore__ inline void CopyOut(int32_t progress) {
    LocalTensor<half> yLocal = outQueue.DeQue<half>();
    uint32_t length = (progress == tileNum - 1) ? lastTileLength : tileLength;
    DataCopy(yGm[progress * tileLength], yLocal, length * sizeof(half));
    outQueue.FreeTensor(yLocal);
  }

 private:
  TPipe pipe;
  TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
  TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;

  GlobalTensor<half> xGm;
  GlobalTensor<half> yGm;

  uint32_t totalLength = 0;
  uint32_t blockDim = 0;
  uint32_t blockLength = 0;
  uint32_t tileNum = 0;
  uint32_t tileLength = 0;
  uint32_t lastTileLength = 0;
};

// 核函数：_host_ 侧通过 KernelLaunch 方式调用
extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling) {
  GET_TILING_DATA(tilingData, tiling);
  KernelAtanh op;
  op.Init(x, y, tilingData);
  op.Process();
}
