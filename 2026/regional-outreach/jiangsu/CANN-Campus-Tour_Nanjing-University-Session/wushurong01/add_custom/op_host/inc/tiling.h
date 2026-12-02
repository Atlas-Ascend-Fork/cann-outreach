/**
 * @file tiling.h
 * @brief AddCustom 算子 tiling 数据结构定义与 tiling 函数声明
 */
#ifndef ADD_CUSTOM_OP_HOST_TILING_H_
#define ADD_CUSTOM_OP_HOST_TILING_H_

#include <cstdint>
#include <vector>

#include "tiling/tiling_base.h"
#include "tiling/tiling_data.h"

namespace optiling {

struct AddCustomTiling {
  uint32_t totalSize;  ///< 输入张量元素总数（一维化长度，N2 * N1）
  uint32_t perCore;    ///< 每个核处理的元素数（尾段核按实际长度处理）
  uint32_t blockDim;   ///< 每块处理元素数（对齐到 32 个元素 = 64B）
};

TilingData<AddCustomTiling> TilingAddCustom(const std::vector<om::Tensor> &inputs,
                                            const std::vector<om::Tensor> &outputs,
                                            const om::Context &tilingContext);

}  // namespace optiling

#endif  // ADD_CUSTOM_OP_HOST_TILING_H_
