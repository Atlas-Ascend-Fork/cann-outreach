/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子 host 侧 tiling 函数
 */
#include "add_custom_tiling.h"

extern "C" TilingError AddCustomTiling(
    const uint32_t& shapeN2, const uint32_t& shapeN1,
    uint32_t* tiling, const uint32_t& blockDim, uint32_t& tilingSize)
{
    (void)blockDim; // 核数在 kernel 内通过 GetBlockNum() 获取
    if (tiling == nullptr) {
        return TILING_ERROR;
    }
    if (shapeN2 == 0 || shapeN1 == 0) {
        return TILING_ERROR;
    }
    AddCustomTilingData* tilingData = reinterpret_cast<AddCustomTilingData*>(tiling);
    tilingData->totalLength = shapeN2 * shapeN1;
    tilingSize = static_cast<uint32_t>(sizeof(AddCustomTilingData));
    return TILING_SUCCESS;
}
