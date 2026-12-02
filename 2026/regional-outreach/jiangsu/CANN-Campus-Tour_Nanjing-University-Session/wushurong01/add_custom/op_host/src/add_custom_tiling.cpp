/**
 * @file add_custom_tiling.cpp
 * @brief AddCustom 算子 tiling 计算
 *
 * 策略：将 2D 张量 [N2, N1] 一维化为 totalSize = N2 * N1 个元素，
 * 按 AI 核数均分为连续段（每核 perCore 个元素），核内再按 blockDim 分块循环处理。
 */
#include <algorithm>
#include <vector>

#include "tiling/tiling_base.h"
#include "tiling/tiling_data.h"
#include "tiling/platform/platform.h"
#include "tiling/types.h"

#include "tiling.h"

namespace optiling {

namespace {
// 每块最大元素数：4096 个 float16 = 8KB，保证 UB 占用（x/y/z 共 24KB）远低于板端限制
constexpr uint32_t kMaxBlockDim = 4096;
}  // namespace

TilingData<AddCustomTiling> TilingAddCustom(const std::vector<om::Tensor> &inputs,
                                            const std::vector<om::Tensor> &outputs,
                                            const om::Context &tilingContext) {
  (void)outputs;

  AddCustomTiling tiling = {};

  const uint32_t shape0 = inputs[0].GetDim(0);
  const uint32_t shape1 = inputs[0].GetDim(1);
  tiling.totalSize = shape0 * shape1;

  const uint32_t coreCount = tilingContext.GetCoreCount();
  tiling.perCore = (tiling.totalSize + coreCount - 1) / coreCount;

  // 块大小对齐到 32 个元素（64B），便于向量 DMA 与计算
  tiling.blockDim = std::min(tiling.perCore, kMaxBlockDim);
  tiling.blockDim = (tiling.blockDim + 31) / 32 * 32;

  return TilingData<AddCustomTiling>(tiling);
}

}  // namespace optiling
