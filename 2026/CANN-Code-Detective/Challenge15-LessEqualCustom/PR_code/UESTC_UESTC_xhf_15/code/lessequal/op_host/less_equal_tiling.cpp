/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MAX_TILE = 1024;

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
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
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

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const auto* x1 = context->GetInputShape(0);
    const auto* x2 = context->GetInputShape(1);
    const auto* d1 = context->GetInputDesc(0);
    const auto* d2 = context->GetInputDesc(1);
    if (!x1 || !x2 || !d1 || !d2 || d1->GetDataType() != d2->GetDataType()) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = d1->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const auto& a = x1->GetStorageShape();
    const auto& b = x2->GetStorageShape();
    if (a.GetDimNum() != b.GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    int64_t total = 1;
    for (size_t dim = 0; dim < a.GetDimNum(); ++dim) {
        const int64_t extent = a.GetDim(dim);
        if (extent < 0 || extent != b.GetDim(dim) ||
            (extent > 0 && total > (std::numeric_limits<int64_t>::max() - MAX_TILE) / extent)) {
            return ge::GRAPH_FAILED;
        }
        total *= extent;
    }
    // Allow for both input queues, the byte output queue, and vector scratch buffers.
    const int64_t capacity = ubSize > 256 ? std::min<uint64_t>(MAX_TILE, (ubSize - 256) / 34) : 0;
    const int64_t tile = capacity / LESS_EQUAL_VECTOR_ALIGN * LESS_EQUAL_VECTOR_ALIGN;
    if (tile <= 0 || coreNum <= 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t blocks = std::max<int64_t>(1, std::min(coreNum, (total + MAX_TILE - 1) / MAX_TILE));
    const int64_t chunk = (total + blocks - 1) / blocks;
    const int64_t block = std::max<int64_t>(LESS_EQUAL_VECTOR_ALIGN,
        ((chunk + LESS_EQUAL_VECTOR_ALIGN - 1) / LESS_EQUAL_VECTOR_ALIGN) * LESS_EQUAL_VECTOR_ALIGN);
    tiling->totalNum = total;
    tiling->blockFactor = block;
    tiling->ubFactor = std::min(tile, block);
    context->SetBlockDim(std::max<int64_t>(1, (total + block - 1) / block));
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
