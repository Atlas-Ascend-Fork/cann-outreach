/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子 tiling 实现
 *
 * tiling 策略:
 *   将输入张量的总元素数按 AIV 核数均分, 每个核负责连续的一段数据
 *   (blockDim 个元素), 最后一个核负责剩余数据 (不超过 blockDim 个)。
 *   z = x + y 为逐元素运算, x / y / z 三段数据的划分保持一致。
 */

#include "add_custom_tiling.h"

namespace optiling {

// 将总计算量平铺到多个核
// @param [in]  totalSize 总元素数
// @param [in]  coreNum   可用的 AIV 核总数
// @param [out] blockDim  每个核计算的元素数
// @param [out] blockNum  实际需要使用的核数
inline void BlockProcess(uint32_t totalSize, uint32_t coreNum, uint32_t &blockDim,
                         uint32_t &blockNum) {
  // 每个核计算的元素数 (向上取整)
  blockDim = (totalSize + coreNum - 1) / coreNum;
  // 实际需要使用的核数 (向上取整)
  blockNum = (totalSize + blockDim - 1) / blockDim;
}

void AddCustomTilingFunc(TilingData *tiling, uint32_t xLen, uint32_t yLen,
                         const tm_tensor::TilingBase *x, const tm_tensor::TilingBase *y,
                         tm_tensor::TilingBase *z) {
  (void)xLen;
  (void)yLen;
  (void)y;
  (void)z;

  // 获取输入 x 的总元素数
  uint32_t totalSize = static_cast<uint32_t>(x->GetTensorShape(0));
  // 获取当前芯片可用的 AIV 核总数
  uint32_t coreNum = tiling->GetBlockDim();

  // 平铺计算
  BlockProcess(totalSize, coreNum, tiling->blockDim, tiling->blockNum);
  tiling->totalLen = totalSize;
}

}  // namespace optiling
