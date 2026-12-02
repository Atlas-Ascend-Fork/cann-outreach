/**
 * @file add_custom.cpp
 * @brief add_custom 算子的 Kernel 侧实现（Ascend C）。
 *
 * 对两个 float16 张量 x、y 执行逐元素加法，结果写入 z：
 *     z = x + y
 * 采用 double buffer（BUFFER_NUM = 2）流水并行：
 * CopyIn -> Compute -> CopyOut，并处理尾部不足一个分片的数据。
 */
#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

namespace {

constexpr int32_t BUFFER_NUM = 2;  // double buffer 深度

class KernelAdd {
 public:
  __aicore__ inline KernelAdd() {}

  /**
   * 初始化：设置全局张量与片上内存。
   * @param x           输入张量 x 的 GM 地址
   * @param y           输入张量 y 的 GM 地址
   * @param z           输出张量 z 的 GM 地址
   * @param totalLength 元素总数
   * @param tileLength  每片元素数
   */
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileLength) {
    this->totalLength = totalLength;
    this->tileLength = tileLength;

    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));
    zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z));

    pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
  }

  // 主流程：按分片循环执行 CopyIn -> Compute -> CopyOut，最后处理尾部数据
  __aicore__ inline void Process() {
    const uint32_t tileCount = totalLength / tileLength;
    for (uint32_t i = 0; i < tileCount; ++i) {
      CopyIn(i, tileLength);
      Compute(tileLength);
      CopyOut(i, tileLength);
    }
    const uint32_t remain = totalLength - tileCount * tileLength;
    if (remain > 0) {
      CopyIn(tileCount, remain);
      Compute(remain);
      CopyOut(tileCount, remain);
    }
  }

 private:
  __aicore__ inline void CopyIn(uint32_t progress, uint32_t len) {
    LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
    LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
    DataCopy(xLocal, xGm[progress * tileLength], len * sizeof(half));
    DataCopy(yLocal, yGm[progress * tileLength], len * sizeof(half));
    inQueueX.EnQue(xLocal);
    inQueueY.EnQue(yLocal);
  }

  __aicore__ inline void Compute(uint32_t len) {
    LocalTensor<half> xLocal = inQueueX.DeQue<half>();
    LocalTensor<half> yLocal = inQueueY.DeQue<half>();
    LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
    Add(zLocal, xLocal, yLocal, len);  // z = x + y
    outQueueZ.EnQue<half>(zLocal);
    inQueueX.FreeTensor(xLocal);
    inQueueY.FreeTensor(yLocal);
  }

  __aicore__ inline void CopyOut(uint32_t progress, uint32_t len) {
    LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
    DataCopy(zGm[progress * tileLength], zLocal, len * sizeof(half));
    outQueueZ.FreeTensor(zLocal);
  }

  TPipe pipe;
  TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
  TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
  TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
  GlobalTensor<half> xGm;
  GlobalTensor<half> yGm;
  GlobalTensor<half> zGm;
  uint32_t totalLength = 0;
  uint32_t tileLength = 0;
};

}  // namespace

/**
 * Kernel 入口。
 * @param x      输入 x（GM 地址）
 * @param y      输入 y（GM 地址）
 * @param z      输出 z（GM 地址）
 * @param tiling tiling 数据（GM 地址）
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling) {
  GET_TILING_DATA(tilingData, tiling);
  KernelAdd op;
  op.Init(x, y, z, tilingData.totalLength, tilingData.tileLength);
  op.Process();
}
