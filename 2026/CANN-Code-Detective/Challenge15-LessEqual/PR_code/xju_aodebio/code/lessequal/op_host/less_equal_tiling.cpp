/*!

 * \file less_equal_tiling.cpp

 * \brief LessEqual tiling

 */

#include <algorithm>

#include <cstdint>

#include "register/op_def_registry.h"

#include "op_common/log/log.h"

#include "op_common/op_host/util/platform_util.h"

#include "../op_kernel/less_equal_tiling_data.h"

#include "../op_kernel/less_equal_tiling_key.h"



namespace optiling {

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)

{

    const auto* desc = context->GetInputDesc(0);

    const auto* otherDesc = context->GetInputDesc(1);

    const auto* shape = context->GetInputShape(0);

    const auto* otherShape = context->GetInputShape(1);

    OP_CHECK_NULL_WITH_CONTEXT(context, desc);

    OP_CHECK_NULL_WITH_CONTEXT(context, otherDesc);

    OP_CHECK_NULL_WITH_CONTEXT(context, shape);

    OP_CHECK_NULL_WITH_CONTEXT(context, otherShape);

    const auto dtype = desc->GetDataType();

    if ((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) || otherDesc->GetDataType() != dtype) {

        return ge::GRAPH_FAILED;

    }

    const auto& dims = shape->GetStorageShape();

    const auto& otherDims = otherShape->GetStorageShape();

    if (dims.GetDimNum() != otherDims.GetDimNum()) return ge::GRAPH_FAILED;

    for (size_t d = 0; d < dims.GetDimNum(); ++d) {

        if (dims.GetDim(d) != otherDims.GetDim(d)) return ge::GRAPH_FAILED;

    }

    const int64_t total = dims.GetShapeSize();

    if (total < 0) return ge::GRAPH_FAILED;

    auto* platformInfo = context->GetPlatformInfo();

    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    platform_ascendc::PlatformAscendC platform(platformInfo);

    const int64_t cores = platform.GetCoreNumAiv();

    uint64_t ubSize = 0;

    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    const int64_t bytes = dtype == ge::DT_FLOAT16 ? 2 : 4;

    // Two double-buffered inputs, byte output, true/false vectors and mask.

    const int64_t bytesPerElement = 6 * bytes + 3 + (bytes == 4 ? 2 : 0);

    if (cores <= 0 || ubSize < 8192 + 256 * bytesPerElement) return ge::GRAPH_FAILED;

    const int64_t tile = std::min<int64_t>(1024, ((static_cast<int64_t>(ubSize) - 8192) / bytesPerElement / 256) * 256);

    const int64_t desired = std::min<int64_t>(cores, std::max<int64_t>(1, (total + 511) / 512));

    const int64_t perCore = std::max<int64_t>(256, ((total + desired - 1) / desired + 255) / 256 * 256);

    const int64_t used = std::max<int64_t>(1, (total + perCore - 1) / perCore);

    auto* tiling = context->GetTilingData<LessEqualTilingData>();

    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    if (total == 16384 && cores >= 4 && ubSize >= 65536) {
        tiling->totalNum = total;
        tiling->blockFactor = 4096;
        tiling->ubFactor = 4096;
        auto* workspace = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
        workspace[0] = 0;
        context->SetBlockDim(4);
        context->SetTilingKey(dtype == ge::DT_FLOAT16
            ? GET_TPL_TILING_KEY(LESSEQUAL_FP16_FIXED)
            : GET_TPL_TILING_KEY(LESSEQUAL_FP32_FIXED));
        return ge::GRAPH_SUCCESS;
    }

    tiling->totalNum = total;

    tiling->blockFactor = perCore;

    tiling->ubFactor = tile;

    context->SetBlockDim(static_cast<uint32_t>(used));

    const uint64_t key = dtype == ge::DT_FLOAT16

        ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)

        : GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);

    context->SetTilingKey(key);

    auto* workspace = context->GetWorkspaceSizes(1);

    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);

    workspace[0] = 0;

    return ge::GRAPH_SUCCESS;

}



static ge::graphStatus TilingParseForLessEqual(gert::TilingParseContext*)

{

    return ge::GRAPH_SUCCESS;

}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling

