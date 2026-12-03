/*!
 * \file relu_tiling.cpp
 * \brief Relu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/relu_tiling_data.h"
#include "../op_kernel/relu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_CORE_BYTES = 8192;
constexpr int64_t CORE_ALIGN_ELEMENTS = 512;
constexpr int64_t VECTOR_BYTES = 256;
constexpr int64_t DMA_ALIGN_BYTES = 512;
constexpr int64_t BUFFER_PADDING_BYTES = 256;
constexpr int64_t MAX_TILE_BYTES = 255 * VECTOR_BYTES;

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

static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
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

    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const auto* shape = context->GetInputShape(0);
    const auto* tensorDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, tensorDesc);
    const auto dtype = tensorDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "Relu supports float16 and float32"), return ge::GRAPH_FAILED);

    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t repeatElements = VECTOR_BYTES / typeSize;
    const int64_t tileAlignElements = DMA_ALIGN_BYTES / typeSize;
    const int64_t totalNum = EnsureNotScalar(shape->GetStorageShape()).GetShapeSize();
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "invalid input shape"), return ge::GRAPH_FAILED);
    tiling->totalNum = totalNum;
    tiling->blockFactor = CORE_ALIGN_ELEMENTS;
    tiling->ubFactor = repeatElements;
    int64_t usedCoreNum = 1;

    if (totalNum > 0) {
        const int64_t workCores = CeilDiv(totalNum, MIN_CORE_BYTES / typeSize);
        coreNum = workCores < coreNum ? workCores : coreNum;
        tiling->blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), CORE_ALIGN_ELEMENTS);
        usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);

        // One input and one output. Include padding in both buffer modes.
        OP_CHECK_IF(ubSize < 4 * (DMA_ALIGN_BYTES + BUFFER_PADDING_BYTES),
            OP_LOGE(context, "insufficient UB"), return ge::GRAPH_FAILED);
        const int64_t ubBytes = static_cast<int64_t>(ubSize);
        int64_t singleCapacity = FloorAlign(
            (ubBytes / 2 - BUFFER_PADDING_BYTES) / typeSize, tileAlignElements);
        const int64_t maxTileElements = FloorAlign(MAX_TILE_BYTES / typeSize, tileAlignElements);
        singleCapacity = singleCapacity < maxTileElements ? singleCapacity : maxTileElements;
        if (tiling->blockFactor <= singleCapacity) {
            tiling->ubFactor = tiling->blockFactor;
        } else {
            const int64_t doubleCapacity = FloorAlign(
                (ubBytes / 4 - BUFFER_PADDING_BYTES) / typeSize, tileAlignElements);
            tiling->ubFactor = doubleCapacity < maxTileElements ? doubleCapacity : maxTileElements;
        }
    }
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ReluCompileInfo {};

IMPL_OP_OPTILING(Relu).Tiling(ReluTilingFunc).TilingParse<ReluCompileInfo>(TilingParseForRelu);

} // namespace optiling
