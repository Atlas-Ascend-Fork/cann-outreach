/**
 * @file tiling_add_custom.cpp
 * @brief AddCustom tiling 函数：校验 2 维 / float16 / ND / 三张量同形状，并生成 tiling 数据
 */
#include <cstdint>

#include "tiling/platform.h"
#include "tiling/tiling_api.h"
#include "tiling/common.h"
#include "add_custom_tiling.h"

using namespace Tiling;

TilingError AddCustomTilingFunc(TilingData *tiling)
{
    if (tiling == nullptr) {
        return TILING_FAILED;
    }

    tiling->SetTilingDataSize(sizeof(AddCustomTilingData));
    AddCustomTilingData *tilingData = static_cast<AddCustomTilingData *>(tiling->GetTilingData());
    if (tilingData == nullptr) {
        return TILING_DATA_ERROR;
    }

    const TensorDesc *xDesc = tiling->GetInputDesc(0);
    const TensorDesc *yDesc = tiling->GetInputDesc(1);
    const TensorDesc *zDesc = tiling->GetOutputDesc(0);
    if (xDesc == nullptr || yDesc == nullptr || zDesc == nullptr) {
        return TILING_INPUT_DESC_ERROR;
    }

    if (xDesc->GetDimCount() != 2 || yDesc->GetDimCount() != 2 || zDesc->GetDimCount() != 2) {
        return TILING_INPUT_DESC_ERROR;
    }
    if (xDesc->GetDataType() != DataType::FLOAT16 || yDesc->GetDataType() != DataType::FLOAT16 ||
        zDesc->GetDataType() != DataType::FLOAT16) {
        return TILING_INPUT_DESC_ERROR;
    }
    if (xDesc->GetFormat() != Format::ND || yDesc->GetFormat() != Format::ND ||
        zDesc->GetFormat() != Format::ND) {
        return TILING_INPUT_DESC_ERROR;
    }

    const int64_t xShape[2] = {xDesc->GetDim(0), xDesc->GetDim(1)};
    const int64_t yShape[2] = {yDesc->GetDim(0), yDesc->GetDim(1)};
    const int64_t zShape[2] = {zDesc->GetDim(0), zDesc->GetDim(1)};
    for (int d = 0; d < 2; d++) {
        if (xShape[d] < 0 || yShape[d] < 0 || zShape[d] < 0 ||
            xShape[d] != yShape[d] || xShape[d] != zShape[d]) {
            return TILING_INPUT_DESC_ERROR;
        }
    }

    tilingData->shape[0] = zShape[0];
    tilingData->shape[1] = zShape[1];
    tilingData->totalSize = zShape[0] * zShape[1];
    return TILING_SUCCESS;
}
