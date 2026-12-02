/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子 tiling 函数实现
 *
 * add_custom: z = x + y (逐元素加法)
 * Shape: [N2, N1] 2 维; DataType: float16; Format: ND
 *
 * tiling 策略:
 *   - 逐元素加法各元素相互独立, 可将 2 维张量展平为一维处理;
 *   - 计算总元素数 totalSize = N2 * N1 并写入 tiling 数据;
 *   - 内核侧依据 GetBlockDim() / GetBlockIdx() 将 totalSize 均匀划分到各 AI Core,
 *     并按固定块大小 (与内核 MAX_BLOCK_SIZE 一致) 循环搬运计算。
 */

#include "add_custom_tiling.h"

#include "tiling/base/tiling_base.h"

namespace tiling {

TilingError AddCustomTilingFunc(const BaseAttrRefMap &attrs,
                                const std::vector<TensorDesc> &inputs,
                                const std::vector<TensorDesc> &outputs,
                                BasePrimitiveDesc &primitiveDesc,
                                uint8_t **tilingData,
                                size_t *tilingSize) {
  (void)attrs;
  (void)primitiveDesc;

  if (inputs.size() != 2 || outputs.size() != 1) {
    return TILING_ERROR_INPUT_ILLEGAL;
  }

  const TensorDesc &xDesc = inputs[0];
  const TensorDesc &yDesc = inputs[1];
  const TensorDesc &zDesc = outputs[0];

  // 校验: 输入 x/y 形状一致, 输出 z 与 x 一致
  const Shape &xShape = xDesc.GetShape();
  const Shape &yShape = yDesc.GetShape();
  const Shape &zShape = zDesc.GetShape();
  if (xShape != yShape || xShape != zShape) {
    return TILING_ERROR_INPUT_ILLEGAL;
  }

  // 仅支持 2 维 [N2, N1] 张量
  if (xShape.GetDimNum() != 2) {
    return TILING_ERROR_INPUT_ILLEGAL;
  }

  // 总元素数 totalSize = N2 * N1 (逐元素运算, 展平为一维)
  uint32_t totalSize = 1;
  for (uint32_t i = 0; i < xShape.GetDimNum(); ++i) {
    totalSize *= xShape.GetDim(i);
  }
  if (totalSize == 0) {
    return TILING_ERROR_INPUT_ILLEGAL;
  }

  // 写入 tiling 数据: [totalSize]
  auto data = reinterpret_cast<uint32_t *>(*tilingData);
  data[0] = totalSize;
  *tilingSize = sizeof(uint32_t);

  return TILING_OK;
}

}  // namespace tiling
