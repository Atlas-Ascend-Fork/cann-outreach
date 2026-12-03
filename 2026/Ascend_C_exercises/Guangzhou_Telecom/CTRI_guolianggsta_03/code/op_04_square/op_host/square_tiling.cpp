/*!
 * \file square_tiling.cpp
 * \brief Square 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/square_tiling_data.h"
#include "../op_kernel/square_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
// GM 按 512B 粒度对齐（910B 上接近满带宽）。
constexpr int64_t GM_ALIGN_SIZE = 512;
// 单次 DMA ≥16KB 时 UB<->HBM 带宽才接近峰值；同时用它约束每核最小任务量。
constexpr int64_t MIN_DMA_BYTES = 16384;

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

static ge::graphStatus SquareTilingFunc(gert::TilingContext* context)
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

    SquareTilingData* tiling = context->GetTilingData<SquareTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 输入 shape / dtype
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape inputShape = EnsureNotScalar(inputShapePtr->GetStorageShape());
    const int64_t totalNum = inputShape.GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const int64_t typeSize = (inputDesc->GetDataType() == ge::DT_FLOAT) ? 4 : 2;
    const int64_t alignNum = GM_ALIGN_SIZE / typeSize;
    const int64_t minDmaNum = MIN_DMA_BYTES / typeSize;

    int64_t blockFactor = alignNum;
    int64_t ubFactor = alignNum;
    int64_t usedCoreNum = 1;
    if (totalNum > 0) {
        // 每核任务量至少为一次 16KB DMA；数据不足时收敛核数，
        // 避免中等数据量被切成大量几 KB 的小 DMA。
        int64_t usefulCoreNum = totalNum / minDmaNum;
        if (usefulCoreNum < 1) {
            usefulCoreNum = 1;
        }
        if (usefulCoreNum > coreNum) {
            usefulCoreNum = coreNum;
        }
        // 512B 对齐保证各核 GM 起始地址以及每个 chunk 的地址都对齐，
        // 主体搬运可走 DataCopy 快路径。
        blockFactor = CeilAlign(CeilDiv(totalNum, usefulCoreNum), alignNum);
        usedCoreNum = CeilDiv(totalNum, blockFactor);
        if (usedCoreNum > usefulCoreNum) {
            usedCoreNum = usefulCoreNum;
        }
        // UB 切分：input/output 两个队列，各 BUFFER_NUM 块做 double buffer。
        ubFactor = FloorAlign(static_cast<int64_t>(ubSize) / (2 * SQUARE_BUFFER_NUM * typeSize), alignNum);
        if (ubFactor < minDmaNum) {
            ubFactor = minDmaNum;
        }
        if (ubFactor > blockFactor) {
            ubFactor = blockFactor;
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSquare([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SquareCompileInfo {};

IMPL_OP_OPTILING(Square).Tiling(SquareTilingFunc).TilingParse<SquareCompileInfo>(TilingParseForSquare);

} // namespace optiling
