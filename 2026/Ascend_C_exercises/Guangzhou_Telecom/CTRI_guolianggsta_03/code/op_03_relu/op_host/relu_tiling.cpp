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
// 910B 上 GM 访问按 512B 粒度对齐可接近满带宽（32B 对齐约 70%）。
constexpr int64_t GM_ALIGN_SIZE = 512;
// 单次 DMA ≥16KB 时 UB<->HBM 带宽才接近峰值；同时用它约束每核最小任务量。
constexpr int64_t MIN_DMA_SIZE = 16384;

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

    // 输入 shape / dtype
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape inputShape = EnsureNotScalar(inputShapePtr->GetStorageShape());
    const int64_t totalNum = inputShape.GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const int64_t typeSize = (inputDesc->GetDataType() == ge::DT_FLOAT) ? 4 : 2;
    const int64_t gmAlignNum = GM_ALIGN_SIZE / typeSize;
    const int64_t minDmaNum = MIN_DMA_SIZE / typeSize;

    int64_t blockFactor = gmAlignNum;
    int64_t ubFactor = gmAlignNum;
    int64_t usedCoreNum = 1;
    if (totalNum > 0) {
        // 每核任务量至少为一次 16KB DMA；数据不足时收敛核数，
        // 避免出现单核只有几 KB 的碎片化 DMA。
        int64_t usefulCoreNum = totalNum / minDmaNum;
        if (usefulCoreNum < 1) {
            usefulCoreNum = 1;
        }
        if (usefulCoreNum > coreNum) {
            usefulCoreNum = coreNum;
        }
        // 512B 对齐保证每核 GM 起始地址与每个 chunk 地址都满足 910B 最优粒度。
        blockFactor = CeilAlign(CeilDiv(totalNum, usefulCoreNum), gmAlignNum);
        if (blockFactor < minDmaNum) {
            blockFactor = minDmaNum;
        }

        // UB 切分：input/output 两个队列各 BUFFER_NUM 块，double buffer；
        // 910B 上单次搬运量为 48KB（fp32），远大于 16KB 下限。
        int64_t ubMax = FloorAlign(static_cast<int64_t>(ubSize) / (2 * RELU_BUFFER_NUM * typeSize), gmAlignNum);
        if (ubMax < gmAlignNum) {
            ubMax = gmAlignNum;
        }
        if (ubMax > blockFactor) {
            ubMax = blockFactor;
        }
        // 优先选能整除 blockFactor 的 ubFactor（不小于 16KB）：这样非尾核的
        // 每个 chunk 都是整块，DataCopyPad 只出现在最后一个核的最后一个 chunk，
        // 同时不改变每核任务量、不牺牲并行度。
        ubFactor = ubMax;
        for (int64_t u = ubMax; u >= minDmaNum; u -= gmAlignNum) {
            if (blockFactor % u == 0) {
                ubFactor = u;
                break;
            }
        }

        usedCoreNum = CeilDiv(totalNum, blockFactor);
        if (usedCoreNum > usefulCoreNum) {
            usedCoreNum = usefulCoreNum;
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16) {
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
