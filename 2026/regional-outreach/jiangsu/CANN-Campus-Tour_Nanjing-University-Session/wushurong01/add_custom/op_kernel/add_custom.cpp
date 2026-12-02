/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 kernel 实现（Ascend C）
 *
 * 逐元素加法 z = x + y；x、y、z 为 float16、ND 格式 2D 张量 [N2, N1]。
 * 多核切分：张量一维化后按核均分为连续段，核内按 blockDim 分块，
 * 每块执行 “取数 -> 向量加法 -> 回写”。
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace optiling {
struct AddCustomTiling {
  uint32_t totalSize;  ///< 与 op_host/inc/tiling.h 中的结构体必须保持一致
  uint32_t perCore;
  uint32_t blockDim;
};
}  // namespace optiling

extern "C" __global__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z) {
  optiling::AddCustomTiling tiling;
  (void)CopyInFromTiling(&tiling, sizeof(optiling::AddCustomTiling));

  __gm__ half *xGm = reinterpret_cast<__gm__ half *>(x);
  __gm__ half *yGm = reinterpret_cast<__gm__ half *>(y);
  __gm__ half *zGm = reinterpret_cast<__gm__ half *>(z);

  const uint32_t coreId = GetBlockDim(0);
  const uint32_t coreOffset = coreId * tiling.perCore;
  if (coreOffset >= tiling.totalSize) {
    return;
  }
  uint32_t remaining = tiling.totalSize - coreOffset;
  if (remaining > tiling.perCore) {
    remaining = tiling.perCore;
  }

  // UB 分配 x/y/z 三块，每块 blockDim 个元素（blockDim 已对齐到 32 个元素）
  TBuf<__ubuf__> ub;
  LocalTensor<half> xLocal = ub.Get<half>(tiling.blockDim);
  LocalTensor<half> yLocal = ub.Get<half>(tiling.blockDim);
  LocalTensor<half> zLocal = ub.Get<half>(tiling.blockDim);

  uint32_t done = 0;
  while (remaining > 0) {
    const uint32_t offset = coreOffset + done;
    const uint32_t curSize = (remaining >= tiling.blockDim) ? tiling.blockDim : remaining;
    // 计算长度补齐到 32 个元素，尾部块多余部分只读 UB 合法区域，回写时只写 curSize
    const uint32_t computeSize = (curSize + 31) / 32 * 32;

    DataCopy(xLocal, xGm + offset, curSize);
    DataCopy(yLocal, yGm + offset, curSize);
    Add(zLocal, xLocal, yLocal, computeSize);
    DataCopy(zGm + offset, zLocal, curSize);

    done += curSize;
    remaining -= curSize;
  }
}
