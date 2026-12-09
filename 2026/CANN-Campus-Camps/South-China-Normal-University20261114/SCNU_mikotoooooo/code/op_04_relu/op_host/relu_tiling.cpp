
/*!
 * \file relu_tiling.cpp
 * \brief Relu 算子 Tiling 实现
 */

#include <cstdint>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/relu_tiling_data.h"
#include "../op_kernel/relu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;

static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
{
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());

    uint32_t schMode = RELU_TPL_SCH_MODE_0;

    ASCENDC_TPL_SEL_PARAM(context, DT_X, schMode);

    uint32_t typeSize = 0;

    if (inputDesc->GetDataType() == ge::DT_FLOAT) {
        typeSize = 4;
    } else if (inputDesc->GetDataType() == ge::DT_FLOAT16) {
        typeSize = 2;
    } else {
        OP_LOGE(context, "Relu only supports float32 and float16.");
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    int64_t totalNum = xShape->GetStorageShape().GetShapeSize();

    OP_CHECK_IF(
        totalNum <= 0,
        OP_LOGE(context, "Relu input size is invalid."),
        return ge::GRAPH_FAILED);

    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(
        platform_ascendc::CoreMemType::UB, ubSize);

    OP_CHECK_IF(
        coreNum <= 0 || ubSize <= 0,
        OP_LOGE(context, "Invalid AIV core number or UB size."),
        return ge::GRAPH_FAILED);

    const int64_t alignNum = 32 / typeSize;
    const int64_t bufferNum = 2;
    const int64_t perElementBytes = typeSize * bufferNum * 2;
    const int64_t usableUb = static_cast<int64_t>(ubSize) * 3 / 4;

    int64_t ubFactor = FloorAlign(
        usableUb / perElementBytes, alignNum);

    OP_CHECK_IF(
        ubFactor < alignNum,
        OP_LOGE(context, "UB space is insufficient."),
        return ge::GRAPH_FAILED);

    int64_t blockFactor = CeilDiv(totalNum, coreNum);

    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);

    if (usedCoreNum > coreNum) {
        usedCoreNum = coreNum;
    }

    ReluTilingData* tiling =
        context->GetTilingData<ReluTilingData>();

    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);

    workspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRelu(
    gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ReluCompileInfo {};

IMPL_OP_OPTILING(Relu)
    .Tiling(ReluTilingFunc)
    .TilingParse<ReluCompileInfo>(TilingParseForRelu);

} // namespace optiling
