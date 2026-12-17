/*!
 * \file less_equal_tiling.cpp
 * \brief Shape-based partitioning and dtype-aware UB planning.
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
constexpr int64_t ALIGN_ELEMENTS = 128;
constexpr int64_t MAX_TILE_ELEMENTS = 1024;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(coreNum <= 0 || ubSize <= 1024, OP_LOGE(context, "Invalid platform memory or cores"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetInputInfo(gert::TilingContext* context, int64_t& total, int64_t& typeSize)
{
    auto* x1 = context->GetInputShape(0);
    auto* x2 = context->GetInputShape(1);
    auto* desc1 = context->GetInputDesc(0);
    auto* desc2 = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc1);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc2);
    const auto dtype = desc1->GetDataType();
    OP_CHECK_IF((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) || dtype != desc2->GetDataType(),
                OP_LOGE(context, "Expected matching float32 or float16 inputs"), return ge::GRAPH_FAILED);
    const auto& shape1 = x1->GetStorageShape();
    const auto& shape2 = x2->GetStorageShape();
    OP_CHECK_IF(shape1.GetDimNum() != shape2.GetDimNum(), OP_LOGE(context, "Shape rank mismatch"),
                return ge::GRAPH_FAILED);
    total = 1;
    for (size_t i = 0; i < shape1.GetDimNum(); ++i) {
        const int64_t dim = shape1.GetDim(i);
        OP_CHECK_IF(dim <= 0 || dim != shape2.GetDim(i) || total > INT64_MAX / dim,
                    OP_LOGE(context, "Invalid input shape"), return ge::GRAPH_FAILED);
        total *= dim;
    }
    OP_CHECK_IF(total % ALIGN_ELEMENTS != 0, OP_LOGE(context, "Input must be 128-element aligned"),
                return ge::GRAPH_FAILED);
    typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    int64_t total = 0;
    int64_t typeSize = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetInputInfo(context, total, typeSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetInputInfo failed"), return ge::GRAPH_FAILED);
    auto* tiling = context->GetTilingData<LessEqualTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    const int64_t desiredCores = CeilDiv(total, MAX_TILE_ELEMENTS);
    const int64_t activeCores = desiredCores < coreNum ? desiredCores : coreNum;
    const int64_t blockFactor = CeilAlign(CeilDiv(total, activeCores), ALIGN_ELEMENTS);
    // Double-buffered inputs/output plus mask and two half constants.
    const int64_t memoryLimit = static_cast<int64_t>((ubSize - 1024) / (4 * typeSize + 7));
    const int64_t ubFactor = (memoryLimit / ALIGN_ELEMENTS) * ALIGN_ELEMENTS;
    OP_CHECK_IF(ubFactor < ALIGN_ELEMENTS, OP_LOGE(context, "Insufficient UB"), return ge::GRAPH_FAILED);
    tiling->totalNum = total;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor < MAX_TILE_ELEMENTS ? ubFactor : MAX_TILE_ELEMENTS;
    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(CeilDiv(total, blockFactor)));
    context->SetTilingKey(typeSize == 2 ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)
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
