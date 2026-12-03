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
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

// Kernel 侧每个队列的 double buffer 份数
constexpr int64_t BUFFER_NUM = 2;
// 多核切分按 32B 元素数对齐
constexpr int64_t BLOCK_ALIGN_BYTES = 32;
// UB 切分按 256B 元素数对齐
constexpr int64_t UB_ALIGN_BYTES = 256;
// 预留少量 UB 余量，避免刚好占满
constexpr int64_t UB_RESERVED_BYTES = 1024;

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

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dataType = inputDesc->GetDataType();
    // float16/bf16 占 2 字节，float 占 4 字节
    const bool isHalf = (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16);
    const int64_t elemBytes = isHalf ? 2 : 4;

    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape shape = EnsureNotScalar(inputShapePtr->GetStorageShape());
    int64_t totalNum = shape.GetShapeSize();
    if (totalNum < 0) {
        totalNum = 0;
    }
    tiling->totalNum = totalNum;

    // 1. 多核切分：用足 AIV 核数，blockFactor 按 32B 向上对齐
    int64_t usedCoreNum = 1;
    if (totalNum > 0) {
        const int64_t blockAlign = BLOCK_ALIGN_BYTES / elemBytes; // 32B 对应元素个数
        int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), blockAlign);
        usedCoreNum = CeilDiv(totalNum, blockFactor);
        tiling->blockFactor = blockFactor;
    } else {
        tiling->blockFactor = 1;
    }

    // 2. UB 切分：输入/输出两个队列各 BUFFER_NUM 份，按 256B 对齐，取 UB 预算最大值
    const int64_t ubAlign = UB_ALIGN_BYTES / elemBytes;
    int64_t usableUb = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
    if (usableUb <= 0) {
        usableUb = static_cast<int64_t>(ubSize);
    }
    int64_t maxElemNum = usableUb / (2 * BUFFER_NUM * elemBytes);
    int64_t ubFactor = FloorAlign(maxElemNum, ubAlign);
    if (ubFactor < ubAlign) {
        ubFactor = ubAlign;
    }
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey（分派逻辑保持不变）
    uint64_t tilingKey;
    if (isHalf) {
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