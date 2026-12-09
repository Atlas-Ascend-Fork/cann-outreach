/*!
 * \file tanh_tiling.cpp
 * \brief Tanh tiling for round-robin direct-intrinsic tiles.
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/tanh_tiling_data.h"
#include "../op_kernel/tanh_tiling_key.h"

#include <algorithm>
#include <cstdint>

namespace optiling {

using Ops::Base::CeilDiv;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_ALIGN_BYTES = 32;
constexpr int64_t UB_RESERVE_BYTES = 32 * 1024;
constexpr int64_t MAX_TILE_ELEMENTS = 4096;

static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto platform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = platform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TanhTilingFunc(gert::TilingContext* context)
{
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

    TanhTilingData* tiling = context->GetTilingData<TanhTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    const ge::DataType dtype = inputDesc->GetDataType();
    uint64_t tilingKey = TANH_TPL_SCH_MODE_1;
    int64_t typeBytes = sizeof(float);
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = TANH_TPL_SCH_MODE_0;
        typeBytes = sizeof(uint16_t);
    } else if (dtype != ge::DT_FLOAT) {
        OP_LOGE(context, "Tanh only supports float16 and float32");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& shape = inputShape->GetStorageShape();
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "negative input shape"), return ge::GRAPH_FAILED);
        if (dim == 0) {
            totalNum = 0;
            continue;
        }
        OP_CHECK_IF(
            totalNum > INT64_MAX / dim,
            OP_LOGE(context, "input element count overflow"),
            return ge::GRAPH_FAILED);
        totalNum *= dim;
    }

    const int64_t alignElements = UB_ALIGN_BYTES / typeBytes;
    const uint64_t usableUb =
        ubSize > UB_RESERVE_BYTES ? ubSize - UB_RESERVE_BYTES : ubSize;
    const int64_t bytesPerElement = 4 * typeBytes;
    int64_t tileLength = static_cast<int64_t>(usableUb / bytesPerElement);
    tileLength = tileLength / alignElements * alignElements;
    tileLength = std::min(tileLength, MAX_TILE_ELEMENTS);
    if (tileLength < alignElements) {
        tileLength = alignElements;
    }

    int64_t tileCount = totalNum == 0 ? 0 : CeilDiv(totalNum, tileLength);
    int64_t blockDim = std::min(coreNum, std::max<int64_t>(tileCount, 1));

    tiling->totalNum = totalNum;
    tiling->tileLength = tileLength;
    tiling->tileCount = tileCount;
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(GET_TPL_TILING_KEY(tilingKey));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForTanh([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct TanhCompileInfo {};

IMPL_OP_OPTILING(Tanh).Tiling(TanhTilingFunc).TilingParse<TanhCompileInfo>(TilingParseForTanh);

} // namespace optiling
