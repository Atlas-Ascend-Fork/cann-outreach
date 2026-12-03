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

static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
{
    // TODO: 实现 Tiling 逻辑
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

    auto inputDesc = context->GetInputDesc(0);
    ge::DataType inputDtype = inputDesc != nullptr ? inputDesc->GetDataType() : ge::DT_FLOAT;
    const int64_t typeSize = (inputDtype == ge::DT_FLOAT16 || inputDtype == ge::DT_BF16) ? 2 : TYPE_SIZE;

    auto inputShape = context->GetInputShape(0);
    int64_t totalNum = inputShape != nullptr ? inputShape->GetStorageShape().GetShapeSize() : 0;
    if (totalNum < 0) {
        totalNum = 0;
    }
    tiling->totalNum = totalNum;

    if (totalNum == 0) {
        tiling->blockFactor = 1;
        tiling->ubFactor = 256 / typeSize;
        context->SetBlockDim(1);
    } else {
        // 多核切分：每个核至少处理 MIN_SPLIT_THRESHOLD 个元素，每核元素数按 512 对齐。
        constexpr int64_t BLOCK_ALIGN = 512;
        int64_t coreNumEff = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
        if (coreNumEff > coreNum) {
            coreNumEff = coreNum;
        }
        if (coreNumEff < 1) {
            coreNumEff = 1;
        }
        int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNumEff), BLOCK_ALIGN);
        if (blockFactor < 1) {
            blockFactor = 1;
        }
        int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
        if (usedCoreNum < 1) {
            usedCoreNum = 1;
        }
        if (usedCoreNum > coreNum) {
            usedCoreNum = coreNum;
        }

        // UB 切分：double buffer 下输入/输出队列共 BUFFER_NUM*2 份，单份元素数按 256B 对齐。
        constexpr int64_t BUFFER_NUM = 2;
        constexpr int64_t UB_RESERVED = 8192;
        int64_t availUb = static_cast<int64_t>(ubSize) - UB_RESERVED;
        if (availUb <= 0) {
            availUb = static_cast<int64_t>(ubSize) / 2;
        }
        int64_t alignCount = 256 / typeSize;
        if (alignCount < 1) {
            alignCount = 1;
        }
        int64_t maxElemNum = availUb / (BUFFER_NUM * 2 * typeSize);
        int64_t ubFactor = FloorAlign(maxElemNum, alignCount);
        if (ubFactor < alignCount) {
            ubFactor = alignCount;
        }
        if (ubFactor > blockFactor) {
            ubFactor = blockFactor;
        }

        tiling->blockFactor = blockFactor;
        tiling->ubFactor = ubFactor;
        context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    }

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (inputDtype == ge::DT_FLOAT16 || inputDtype == ge::DT_BF16) {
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
