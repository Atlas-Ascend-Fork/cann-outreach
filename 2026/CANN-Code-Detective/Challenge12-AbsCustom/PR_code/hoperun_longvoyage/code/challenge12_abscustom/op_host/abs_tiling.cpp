/*!
 * \file abs_tiling.cpp
 * \brief Abs 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/abs_tiling_data.h"
#include "../op_kernel/abs_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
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

static ge::graphStatus AbsTilingFunc(gert::TilingContext* context)
{
    const auto* inputDesc = context->GetInputDesc(0);
    const auto* inputShape = context->GetInputShape(0);
    auto* tiling = context->GetTilingData<AbsTilingData>();
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    int64_t totalNum = 1;
    const auto& shape = inputShape->GetStorageShape();
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "negative dimension"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(dim > 0 && totalNum > std::numeric_limits<int64_t>::max() / dim,
            OP_LOGE(context, "input size overflow"), return ge::GRAPH_FAILED);
        totalNum *= dim;
    }
    if (shape.GetDimNum() == 0) {
        totalNum = 1;
    }

    const auto dtype = inputDesc->GetDataType();
    int64_t typeSize = 0;
    if (dtype == ge::DT_FLOAT) {
        typeSize = sizeof(float);
    } else if (dtype == ge::DT_FLOAT16) {
        typeSize = sizeof(uint16_t);
    } else {
        OP_LOGE(context, "Abs only supports float32 and float16");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(platformInfo);
    const int64_t maxCoreNum = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(maxCoreNum <= 0 || ubSize == 0,
        OP_LOGE(context, "invalid platform resource"), return ge::GRAPH_FAILED);


    const int64_t alignNum = 32 / typeSize;
    const int64_t blockFactor = totalNum == 0 ? alignNum : CeilAlign(CeilDiv(totalNum, maxCoreNum), alignNum);
    const int64_t usedCoreNum = totalNum == 0 ? 1 : CeilDiv(totalNum, blockFactor);
    const int64_t ubCap = FloorAlign(static_cast<int64_t>(ubSize) / (4 * typeSize), alignNum);
    int64_t ubFactor = CeilAlign(CeilDiv(blockFactor, static_cast<int64_t>(2)), alignNum);
    ubFactor = ubFactor > ubCap ? ubCap : ubFactor;
    ubFactor = ubFactor < alignNum ? alignNum : ubFactor;

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));


    const uint32_t schMode = dtype == ge::DT_FLOAT ? ABS_TPL_SCH_MODE_1 : ABS_TPL_SCH_MODE_0;
    ASCENDC_TPL_SEL_PARAM(context, schMode);
    const uint64_t tilingKey = GET_TPL_TILING_KEY(schMode);
    context->SetTilingKey(tilingKey);

    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAbs([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AbsCompileInfo {};

IMPL_OP_OPTILING(Abs).Tiling(AbsTilingFunc).TilingParse<AbsCompileInfo>(TilingParseForAbs);

} // namespace optiling
