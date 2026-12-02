/*!
 * \file leakyrelu_tiling.cpp
 * \brief Leakyrelu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;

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

static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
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

    LeakyreluTilingData* tiling = context->GetTilingData<LeakyreluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 输入 dtype 与 shape
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    int64_t typeSize = (inputDesc->GetDataType() == ge::DT_FLOAT) ? TYPE_SIZE : (TYPE_SIZE / 2);

    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    gert::Shape inShape = EnsureNotScalar(inputShapePtr->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < inShape.GetDimNum(); i++) {
        totalNum *= inShape.GetDim(i);
    }

    // 属性 negative_slope（未配置时使用默认值 0.01）
    float negativeSlope = 0.01f;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* slopePtr = attrs->GetAttrPointer<float>(0);
        if (slopePtr != nullptr) {
            negativeSlope = *slopePtr;
        }
    }

    // TODO: 设置 tiling 数据
    int64_t alignNum = static_cast<int64_t>(GetUbBlockSize(context)) / typeSize;
    if (alignNum <= 0) {
        alignNum = 1;
    }

    if (totalNum <= 0) {
        totalNum = 1;
    }

    // 小数据时每核分片过小会让 DMA 固定延迟占比过高，收敛核数以放大单次搬运粒度
    constexpr int64_t MIN_CHUNK = 2048;
    if (coreNum > 1 && totalNum < coreNum * MIN_CHUNK) {
        int64_t fitCore = totalNum / MIN_CHUNK;
        if (fitCore < 1) {
            fitCore = 1;
        }
        coreNum = fitCore;
    }

    // DMA 友好粒度：512B。使每核 GM 起始地址与搬运长度都按 512B 对齐，搬运效率最高
    int64_t alignBlk = 512 / typeSize;
    if (alignBlk < alignNum) {
        alignBlk = alignNum;
    }

    // 多核切分：按 512B 对齐后均分到各核，充分并行
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignBlk);
    if (blockFactor <= 0) {
        blockFactor = alignBlk;
    }
    int64_t usedBlockDim = CeilDiv(totalNum, blockFactor);
    uint32_t blockDim = static_cast<uint32_t>((usedBlockDim > 0) ? usedBlockDim : 1);

    // UB 切分：输入双缓冲 + 输出双缓冲，共 4 份
    constexpr int64_t bufferCount = 4;
    int64_t ubMaxNum = static_cast<int64_t>(ubSize) / (typeSize * bufferCount);
    int64_t ubFactor = FloorAlign(ubMaxNum, alignBlk);
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }
    if (ubFactor <= 0) {
        ubFactor = alignNum;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->negativeSlope = negativeSlope;

    context->SetBlockDim(blockDim);

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LeakyreluCompileInfo {};

IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);

} // namespace optiling
