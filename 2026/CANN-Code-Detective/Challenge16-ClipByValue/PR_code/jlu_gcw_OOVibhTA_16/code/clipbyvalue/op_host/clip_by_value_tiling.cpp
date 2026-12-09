/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t UB_RESERVE_BYTES = 16384;
constexpr int64_t NUM_UB_BUFFERS = 8; // 3 VECIN + 1 VECOUT, each double-buffered

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static bool CheckSameValidShape(const gert::Shape& a, const gert::Shape& b)
{
    size_t dims = a.GetDimNum();
    if (dims != b.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < dims; ++i) {
        if (a.GetDim(i) < 0 || a.GetDim(i) != b.GetDim(i)) {
            return false;
        }
    }
    return true;
}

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

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* xShapePtr = context->GetInputShape(0);
    const gert::StorageShape* minShapePtr = context->GetInputShape(1);
    const gert::StorageShape* maxShapePtr = context->GetInputShape(2);
    const gert::StorageShape* yShapePtr = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, minShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShapePtr);

    const auto xDesc = context->GetInputDesc(0);
    const auto minDesc = context->GetInputDesc(1);
    const auto maxDesc = context->GetInputDesc(2);
    const auto yDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, minDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);

    ge::DataType dtype = xDesc->GetDataType();
    if (minDesc->GetDataType() != dtype || maxDesc->GetDataType() != dtype ||
        (yDesc->GetDataType() != ge::DT_UNDEFINED && yDesc->GetDataType() != dtype)) {
        OP_LOGE(context, "Input and output dtypes must match");
        return ge::GRAPH_FAILED;
    }

    uint64_t tilingKey = 0;
    int64_t elemBytes = 4;
    int64_t alignElems = 64;
    int64_t capTile = 4096;
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0);
        elemBytes = 2;
        alignElems = 128;
        capTile = 8192;
    } else if (dtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1);
        elemBytes = 4;
        alignElems = 64;
        capTile = 4096;
    } else {
        OP_LOGE(context, "Unsupported input dtype");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape shapeX = EnsureNotScalar(xShapePtr->GetStorageShape());
    const gert::Shape shapeMin = EnsureNotScalar(minShapePtr->GetStorageShape());
    const gert::Shape shapeMax = EnsureNotScalar(maxShapePtr->GetStorageShape());
    if (!CheckSameValidShape(shapeX, shapeMin) || !CheckSameValidShape(shapeX, shapeMax)) {
        OP_LOGE(context, "Input shapes are invalid or mismatched");
        return ge::GRAPH_FAILED;
    }

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    int64_t totalNum = shapeX.GetShapeSize();
    if (totalNum <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->ubFactor = alignElems;
        context->SetBlockDim(1);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    int64_t wantedCores = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
    int64_t availCores = (wantedCores < coreNum) ? wantedCores : coreNum;
    if (availCores < 1) {
        availCores = 1;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, availCores), alignElems);
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);

    int64_t usableUb = (ubSize > static_cast<uint64_t>(UB_RESERVE_BYTES))
                     ? static_cast<int64_t>(ubSize) - UB_RESERVE_BYTES
                     : static_cast<int64_t>(ubSize) * 75 / 100;
    int64_t maxUbElems = FloorAlign(FloorDiv(usableUb, NUM_UB_BUFFERS * elemBytes), alignElems);
    if (maxUbElems < alignElems) {
        maxUbElems = alignElems;
    }
    int64_t ubFactor = (maxUbElems < capTile) ? maxUbElems : capTile;
    if (blockFactor < ubFactor) {
        ubFactor = blockFactor;
    }
    if (ubFactor < alignElems) {
        ubFactor = alignElems;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling