/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 的 Tiling 计算。
 *
 * 仅下发两个参数：总元素数 totalLength 与单块元素数 tileLength。
 * 多核划分与尾块处理放在 Kernel 侧完成，因此任意二维形状都能完整覆盖。
 */
#include <cstdint>
#include <limits>

#include "register/op_def_registry.h"

#include "../op_kernel/add_custom_tiling_data.h"
#include "../op_kernel/add_custom_tiling_key.h"

namespace optiling {

constexpr uint32_t MAX_BLOCK_DIM = 8U;
constexpr uint32_t TILE_LENGTH = 1024U;

static ge::graphStatus AddCustomTilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *inputX = context->GetInputShape(0);
    const gert::StorageShape *inputY = context->GetInputShape(1);
    const gert::TensorDesc *inputDesc = context->GetInputDesc(0);
    if (inputX == nullptr || inputY == nullptr || inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &xShape = inputX->GetStorageShape();
    const gert::Shape &yShape = inputY->GetStorageShape();
    if (xShape.GetDimNum() != 2U || yShape.GetDimNum() != 2U) {
        return ge::GRAPH_FAILED;
    }
    if (xShape.GetDim(0) != yShape.GetDim(0) ||
        xShape.GetDim(1) != yShape.GetDim(1)) {
        return ge::GRAPH_FAILED;
    }
    if (inputDesc->GetDataType() != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }

    const int64_t dim0 = xShape.GetDim(0);
    const int64_t dim1 = xShape.GetDim(1);
    if (dim0 < 0 || dim1 < 0) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t elementCount =
        static_cast<uint64_t>(dim0) * static_cast<uint64_t>(dim1);
    if (elementCount > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t totalLength = static_cast<uint32_t>(elementCount);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = totalLength;
    tiling->tileLength = TILE_LENGTH;

    uint32_t blockDim = MAX_BLOCK_DIM;
    if (totalLength == 0U) {
        blockDim = 1U;
    } else if (totalLength < MAX_BLOCK_DIM) {
        blockDim = totalLength;
    }
    context->SetBlockDim(blockDim);

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes != nullptr) {
        workspaceSizes[0] = 0U;
    }

    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddCustom(
    [[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddCustomCompileInfo {};

IMPL_OP_OPTILING(AddCustom)
    .Tiling(AddCustomTilingFunc)
    .TilingParse<AddCustomCompileInfo>(TilingParseForAddCustom);

}  // namespace optiling
