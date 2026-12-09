/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto dtype = inputDesc->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    const auto* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const auto& dims = inputShape->GetStorageShape();
    const int64_t elements = dims.GetShapeSize();
    if (elements <= 0 || elements > UINT32_MAX - 1024) {
        return ge::GRAPH_FAILED;
    }
    for (int32_t i = 1; i < 3; ++i) {
        const auto* desc = context->GetInputDesc(i);
        const auto* shape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        const auto& storageShape = shape->GetStorageShape();
        if (desc->GetDataType() != dtype || storageShape.GetDimNum() != dims.GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t d = 0; d < dims.GetDimNum(); ++d) {
            if (storageShape.GetDim(d) != dims.GetDim(d)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    const uint32_t totalNum = static_cast<uint32_t>(elements);

    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const auto* attrs = context->GetAttrs();
    const auto* attribute = attrs ? attrs->GetAttrPointer<float>(0) : nullptr;
    const float value = attribute ? *attribute : 1.0F;

    uint32_t blockDim = 1;
    while (blockDim * 2 <= coreNum && blockDim < 16) {
        blockDim *= 2;
    }
    constexpr uint32_t alignment = 128;
    const uint32_t target = (totalNum + blockDim - 1) / blockDim;
    const uint32_t blockLength = (target + alignment - 1) / alignment * alignment;
    blockDim = (totalNum - 1) / blockLength + 1;
    // A whole block avoids replaying DMA setup and vector fences when it fits in UB.
    const uint64_t ubElements = ubSize / 18;
    const uint64_t maxTile = ubElements / alignment * alignment;
    if (maxTile == 0) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t tileLength = blockLength <= maxTile ? blockLength : static_cast<uint32_t>(maxTile);

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockLength;
    tiling->ubFactor = tileLength;
    tiling->value = value;
    context->SetBlockDim(blockDim);
    const bool fixedTile = blockLength == 1024 && tileLength == 1024 && totalNum % 1024 == 0;
    const bool isHalf = dtype == ge::DT_FLOAT16;
    uint64_t tilingKey = isHalf ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
                                : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    if (fixedTile && value == 1.0F) {
        tilingKey = isHalf ? GET_TPL_TILING_KEY(ADDCMUL_FP16_TILE1024)
                           : GET_TPL_TILING_KEY(ADDCMUL_FP32_TILE1024);
    } else if (fixedTile && value == 0.5F) {
        tilingKey = isHalf ? GET_TPL_TILING_KEY(ADDCMUL_FP16_SCALED_TILE1024)
                           : GET_TPL_TILING_KEY(ADDCMUL_FP32_SCALED_TILE1024);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
