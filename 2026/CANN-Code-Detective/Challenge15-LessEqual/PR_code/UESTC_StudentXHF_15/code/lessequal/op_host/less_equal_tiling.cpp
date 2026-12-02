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

constexpr uint32_t WS_SYS_SIZE = 0;
constexpr int64_t TILE_ELEMENTS = 256;
constexpr int64_t MAX_CORES = 8;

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

    const auto* lhs = context->GetInputShape(0);
    const auto* rhs = context->GetInputShape(1);
    const auto* lhsDesc = context->GetInputDesc(0);
    const auto* rhsDesc = context->GetInputDesc(1);
    if (lhs == nullptr || rhs == nullptr || lhsDesc == nullptr || rhsDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = lhsDesc->GetDataType();
    if ((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) ||
        rhsDesc->GetDataType() != dtype || lhsDesc->GetStorageFormat() != ge::FORMAT_ND ||
        rhsDesc->GetStorageFormat() != ge::FORMAT_ND) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = lhs->GetStorageShape();
    const auto& other = rhs->GetStorageShape();
    if (shape.GetDimNum() != other.GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
        if (shape.GetDim(dim) <= 0 || shape.GetDim(dim) != other.GetDim(dim)) {
            return ge::GRAPH_FAILED;
        }
    }
    const int64_t elements = shape.GetShapeSize();
    // A full tile keeps input vectors, masks and one-byte outputs aligned.
    constexpr uint64_t UB_BYTES = TILE_ELEMENTS * (4 * sizeof(float) + 2 + 3 * sizeof(uint16_t)) +
                                  TILE_ELEMENTS / 8;
    if (elements <= 0 || elements % TILE_ELEMENTS != 0 || ubSize < UB_BYTES) {
        return ge::GRAPH_FAILED;
    }
    const int64_t tiles = elements / TILE_ELEMENTS;
    int64_t blocks = coreNum < MAX_CORES ? coreNum : MAX_CORES;
    while (tiles % blocks != 0) {
        --blocks;
    }
    tiling->totalNum = elements;
    tiling->blockFactor = elements / blocks;
    tiling->ubFactor = TILE_ELEMENTS;
    context->SetBlockDim(static_cast<uint32_t>(blocks));
    context->SetTilingKey(dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)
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
