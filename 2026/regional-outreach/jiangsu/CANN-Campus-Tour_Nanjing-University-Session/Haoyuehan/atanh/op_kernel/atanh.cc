// atanh 算子 Kernel 侧实现 (Ascend C)
// 功能: y = atanh(x)（逐元素反双曲正切）
// 输入/输出: float16, 4D [N4, N3, N2, N1], ND 格式
#include "atanh_tiling.h"

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t VECTOR_NUM = 32;  // 每个向量块包含的 half 元素数
}

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y)
{
  // ---- 1. 申请 pipe/队列, 用于 GM <-> UB 数据搬运 ----
  TPipe pipe;
  __pipe__ TBuf<__gm__ half> xBuf(&pipe);
  __pipe__ TBuf<__gm__ half> yBuf(&pipe);

  TQue<QuePosition::VECIN, 1> xInQ(&pipe, xBuf.GetPhyAddr());
  TQue<QuePosition::VECOUT, 1> yOutQ(&pipe, yBuf.GetPhyAddr());

  // ---- 2. 读取 tiling 并计算本核处理范围 ----
  const AtanhTiling *tiling = GetTiling();
  uint32_t coreIdx = GetBlockIdx();
  uint32_t perCoreSize = tiling->perCoreSize;
  uint32_t totalSize = tiling->totalSize;

  uint32_t offset = coreIdx * perCoreSize;
  uint32_t count = perCoreSize;
  if (offset + count > totalSize) {
    count = totalSize - offset;
  }

  // ---- 3. 逐向量块执行: GM -> UB -> 向量计算 -> GM ----
  uint32_t done = 0;
  while (done < count) {
    uint32_t remain = count - done;
    uint32_t blockCount = (remain >= VECTOR_NUM) ? VECTOR_NUM : remain;

    LocalTensor<half> xLocal = xInQ.AllocTensor<half>();
    LocalTensor<half> yLocal = yOutQ.AllocTensor<half>();

    uint32_t gOffset = (offset + done) * static_cast<uint32_t>(sizeof(half));
    DataCopy(xLocal, x + gOffset, blockCount);

    // y = atanh(x), Ascend C 高阶 API
    Atanh(yLocal, xLocal, blockCount);

    DataCopy(y + gOffset, yLocal, blockCount);

    xInQ.FreeTensor(xLocal);
    yOutQ.FreeTensor(yLocal);

    done += blockCount;
  }
}
