/*!
 * \file relu_tiling.cpp
 * \brief Relu 算子 Tiling 实现
 */

#include <algorithm>
#include <cstdint>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/relu_tiling_data.h"
#include "../op_kernel/relu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t DATA_BLOCK_BYTES = 32;
constexpr int64_t MIN_ELEMENTS_PER_CORE = 1024;
constexpr int64_t BUFFER_NUM = 1;
constexpr int64_t QUEUE_NUM = 2;
constexpr uint64_t UB_RESERVE_BYTES = 8U * 1024U;

static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    platform_ascendc::PlatformAscendC ascendPlatform(platformInfo);
    coreNum = ascendPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0,
        OP_LOGE(context, "available AIV coreNum is invalid"),
        return ge::GRAPH_FAILED);

    ascendPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= UB_RESERVE_BYTES,
        OP_LOGE(context, "UB size is too small"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetElementCount(
    const gert::StorageShape* storageShape, int64_t& totalNum)
{
    if (storageShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& shape = storageShape->GetStorageShape();
    totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0) {
            return ge::GRAPH_FAILED;
        }
        if (dim == 0) {
            totalNum = 0;
            continue;
        }
        if (totalNum > std::numeric_limits<int64_t>::max() / dim) {
            return ge::GRAPH_FAILED;
        }
        totalNum *= dim;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "failed to get platform information"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "failed to set workspace size"),
        return ge::GRAPH_FAILED);

    const auto* inputDesc = context->GetInputDesc(0);
    const auto* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    const ge::DataType dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "Relu only supports float32 and float16"),
        return ge::GRAPH_FAILED);

    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t alignNum = DATA_BLOCK_BYTES / typeSize;

    int64_t totalNum = 0;
    OP_CHECK_IF(GetElementCount(inputShape, totalNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "failed to calculate element count"),
        return ge::GRAPH_FAILED);

    int64_t usedCoreNum = 1;
    int64_t blockFactor = alignNum;
    if (totalNum > 0) {
        usedCoreNum = std::min<int64_t>(
            coreNum, CeilDiv(totalNum, MIN_ELEMENTS_PER_CORE));
        usedCoreNum = std::max<int64_t>(usedCoreNum, 1);
        blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), alignNum);
        usedCoreNum = CeilDiv(totalNum, blockFactor);
    }

    const int64_t maxUbFactor = FloorAlign(
        static_cast<int64_t>(ubSize - UB_RESERVE_BYTES) /
            (QUEUE_NUM * BUFFER_NUM * typeSize),
        alignNum);
    OP_CHECK_IF(maxUbFactor <= 0,
        OP_LOGE(context, "invalid UB tile size"),
        return ge::GRAPH_FAILED);

    const int64_t ubFactor = std::min(blockFactor, maxUbFactor);
    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    uint32_t DT_X = static_cast<uint32_t>(dtype);
    ASCENDC_TPL_SEL_PARAM(context, DT_X);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ReluCompileInfo {};

IMPL_OP_OPTILING(Relu).Tiling(ReluTilingFunc).TilingParse<ReluCompileInfo>(TilingParseForRelu);

} // namespace optiling
