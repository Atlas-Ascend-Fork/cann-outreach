#pragma once

#include <cstdint>

#include "tiling.h"

namespace ge {

/**
 * @brief add_custom 算子 tiling 数据（kernel 侧副本，与 host 侧一致）
 */
struct AddCustomTilingData {
  uint64_t blockDim{0};        // 每个 block 处理的元素数（最后一个 block 除外）
  uint64_t blockNum{0};        // block 总数
  uint64_t blockDimLastBlock{0};  // 最后一个 block 处理的元素数

  BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  TILING_DATA_FIELD_DEF(blockDim, gpy::DataType::UINT64);
  TILING_DATA_FIELD_DEF(blockNum, gpy::DataType::UINT64);
  TILING_DATA_FIELD_DEF(blockDimLastBlock, gpy::DataType::UINT64);
  END_TILING_DATA_DEF()
};

}  // namespace ge
