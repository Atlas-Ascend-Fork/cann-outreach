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
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t SIZE_OF_HALF = 2;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t BUFFER_NUM_HOST = 2;  // 与 kernel 侧 BUFFER_NUM 保持一致（双缓冲）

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

    SquareTilingData* tiling = context->GetTilingData<SquareTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    // 根据输入 dtype 选择 tilingKey（保持模板分派不变）并确定元素字节数
    uint64_t tilingKey;
    int64_t dtypeSize = TYPE_SIZE;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_0);
        dtypeSize = SIZE_OF_HALF;
    } else {
        tilingKey = GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_1);
        dtypeSize = TYPE_SIZE;
    }

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    int64_t totalNum = xShape->GetStorageShape().GetShapeSize();
    if (totalNum < 0) {
        totalNum = 0;
    }

    // 32 字节对齐的每块元素个数，用于保证 UB buffer 与 GM 访问对齐
    int64_t alignNum = static_cast<int64_t>(GetUbBlockSize(context) / static_cast<uint64_t>(dtypeSize));
    if (alignNum <= 0) {
        alignNum = 1;
    }

    int64_t blockFactor;
    int64_t ubFactor;
    int64_t usedCoreNum;
    if (totalNum > 0) {
        // 1. 多核切分：按元素均分到各核，小 shape 时限制使用核数
        int64_t splitCoreNum = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
        splitCoreNum = (splitCoreNum < 1) ? 1 : splitCoreNum;
        splitCoreNum = (splitCoreNum > coreNum) ? coreNum : splitCoreNum;
        blockFactor = CeilAlign(CeilDiv(totalNum, splitCoreNum), alignNum);

        // 2. UB 切分：输入 + 输出各 BUFFER_NUM 份，计算单次可处理元素数
        int64_t ubMaxNum = static_cast<int64_t>(ubSize) / (2 * BUFFER_NUM_HOST * dtypeSize);
        ubFactor = FloorAlign(ubMaxNum, alignNum);
        ubFactor = (ubFactor < 1) ? 1 : ubFactor;
        ubFactor = (ubFactor > blockFactor) ? blockFactor : ubFactor;

        usedCoreNum = CeilDiv(totalNum, blockFactor);
        usedCoreNum = (usedCoreNum < 1) ? 1 : usedCoreNum;
    } else {
        // 空 tensor：仅保留 1 个核与最小对齐 buffer，kernel 侧循环次数为 0
        blockFactor = alignNum;
        ubFactor = alignNum;
        usedCoreNum = 1;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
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
