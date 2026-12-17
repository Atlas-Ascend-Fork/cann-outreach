/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

#include <limits>

namespace optiling {

constexpr uint32_t BLOCK_DIM = 4;
constexpr int64_t UB_BLOCK_BYTES = 32;
constexpr int64_t UB_RESERVE_DEN = 8;
constexpr int64_t QUEUE_NUM = 4;


static ge::graphStatus GetUbSize(gert::TilingContext* context, uint64_t& ubSize)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    return ubSize == 0 ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS;
}

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* x_shape = context->GetInputShape(0);
    if (x_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int64_t data_sz = 1;
    const gert::Shape& shape = x_shape->GetStorageShape();
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        data_sz *= shape.GetDim(i);
    }
    if (data_sz <= 0) {
        return ge::GRAPH_FAILED;
    }
    if (static_cast<uint64_t>(data_sz) > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return ge::GRAPH_FAILED;
    }

    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType dtype = inputDesc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0;
    if (GetUbSize(context, ubSize) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const int64_t typeSize = (dtype == ge::DT_FLOAT) ? 4 : 2;
    const int64_t elemAlign = UB_BLOCK_BYTES / typeSize;
    int64_t usableUb = static_cast<int64_t>(ubSize) - static_cast<int64_t>(ubSize) / UB_RESERVE_DEN;
    int64_t maxTileElems = usableUb / (QUEUE_NUM * typeSize) / elemAlign * elemAlign;
    if (maxTileElems < elemAlign) {
        maxTileElems = elemAlign;
    }

    uint32_t blockDim = BLOCK_DIM;
    if (static_cast<uint64_t>(blockDim) > static_cast<uint64_t>(data_sz)) {
        blockDim = static_cast<uint32_t>(data_sz);
    }
    while (blockDim > 1 && (data_sz % static_cast<int64_t>(blockDim)) != 0) {
        --blockDim;
    }

    const int64_t blockLength = data_sz / static_cast<int64_t>(blockDim);
    int64_t tileNum = (blockLength + maxTileElems - 1) / maxTileElems;
    if (tileNum < 1) {
        tileNum = 1;
    }
    int64_t tileLength = (blockLength + tileNum - 1) / tileNum;
    tileLength = (tileLength + elemAlign - 1) / elemAlign * elemAlign;
    while (tileLength > maxTileElems) {
        ++tileNum;
        tileLength = (blockLength + tileNum - 1) / tileNum;
        tileLength = (tileLength + elemAlign - 1) / elemAlign * elemAlign;
    }

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = static_cast<uint32_t>(data_sz);
    tiling->tileNum = static_cast<uint32_t>(tileNum);

    context->SetBlockDim(blockDim);
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dtype));

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
