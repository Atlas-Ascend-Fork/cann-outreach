/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;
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

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS ||
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<LessEqualTilingData>();
    const auto* x1 = context->GetInputShape(0);
    const auto* x2 = context->GetInputShape(1);
    const auto* desc1 = context->GetInputDesc(0);
    const auto* desc2 = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc1);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc2);
    const auto dtype = desc1->GetDataType();
    OP_CHECK_IF((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) ||
        dtype != desc2->GetDataType() || x1->GetStorageShape() != x2->GetStorageShape(),
        OP_LOGE(context, "LessEqual requires matching float32 or float16 inputs"), return ge::GRAPH_FAILED);
    const int64_t total = x1->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(total < 0, OP_LOGE(context, "Invalid LessEqual shape"), return ge::GRAPH_FAILED);

    constexpr int64_t align = 128; // 256B for half Compare, also aligned for float and byte output.
    constexpr int64_t ubReserve = 4096;
    constexpr int64_t maxTile = 4096;
    const int64_t inputBytes = dtype == ge::DT_FLOAT16 ? 2 : 4;
    // Two double-buffered inputs, one double-buffered byte output, three compute
    // tensors, an optional half conversion tensor, and a bit mask.
    const int64_t bytesPerElement = 7 * inputBytes + 3 + (dtype == ge::DT_FLOAT ? 2 : 0);
    OP_CHECK_IF(ubSize <= ubReserve, OP_LOGE(context, "Insufficient UB"), return ge::GRAPH_FAILED);
    int64_t tile = FloorAlign(static_cast<int64_t>(ubSize - ubReserve) / bytesPerElement, align);
    OP_CHECK_IF(tile < align, OP_LOGE(context, "Insufficient tile capacity"), return ge::GRAPH_FAILED);
    const int64_t block = total == 0 ? align : CeilAlign(CeilDiv(total, coreNum), align);
    tile = tile > maxTile ? maxTile : tile;
    tiling->totalNum = total;
    tiling->blockFactor = block;
    tiling->ubFactor = tile < block ? tile : block;
    context->SetBlockDim(total == 0 ? 1 : CeilDiv(total, block));
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)
                                               : GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
