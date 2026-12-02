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
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

static bool ValidShape(const gert::StorageShape* shape)
{
    if (shape == nullptr) return false;
    const auto& dims = shape->GetStorageShape();
    const auto& origin = shape->GetOriginShape();
    return dims.GetDimNum() == 2 && dims.GetDim(0) == 8 && dims.GetDim(1) == 2048 &&
        origin.GetDimNum() == 2 && origin.GetDim(0) == 8 && origin.GetDim(1) == 2048;
}

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || !ValidShape(context->GetInputShape(0)) ||
        !ValidShape(context->GetInputShape(1)) || !ValidShape(context->GetOutputShape(0)))
        return ge::GRAPH_FAILED;
    const auto* a = context->GetInputDesc(0);
    const auto* b = context->GetInputDesc(1);
    const auto* y = context->GetOutputDesc(0);
    if (!a || !b || !y) return ge::GRAPH_FAILED;
    const auto dtype = a->GetDataType();
    if ((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) ||
        b->GetDataType() != dtype || y->GetDataType() != ge::DT_BOOL ||
        a->GetStorageFormat() != ge::FORMAT_ND || b->GetStorageFormat() != ge::FORMAT_ND ||
        y->GetStorageFormat() != ge::FORMAT_ND || !context->GetPlatformInfo())
        return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    uint32_t blocks = 0, tiles = 0;
    if (!LessEqualPolicy::MakePlan(platform.GetCoreNumAiv(), ub,
            dtype == ge::DT_FLOAT ? 4 : 2, blocks, tiles)) return ge::GRAPH_FAILED;
    auto* data = context->GetTilingData<LessEqualTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!data || !workspace) return ge::GRAPH_FAILED;
    data->totalLength = LessEqualPolicy::kTotalLength;
    data->tileNum = tiles;
    context->SetBlockDim(blocks);
    workspace[0] = 0;
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dtype));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
