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

    // ---------- 1. 读取 shape / dtype ----------
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape inputShape = EnsureNotScalar(inputShapePtr->GetStorageShape());
    int64_t totalNum = inputShape.GetShapeSize();
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "Square: invalid shape size"), return ge::GRAPH_FAILED);

    auto dtypeDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dtypeDesc);
    ge::DataType dataType = dtypeDesc->GetDataType();
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16 && dataType != ge::DT_BF16,
        OP_LOGE(context, "Square: unsupported dtype %d", static_cast<int32_t>(dataType)),
        return ge::GRAPH_FAILED);
    const int64_t dtypeSize =
        (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) ? 2 : TYPE_SIZE;

    // ---------- 2. 多核切分：每核至少 4KB 数据，blockFactor 按 512 元素对齐 ----------
    constexpr int64_t MIN_TILING_BITS_SIZE_PER_CORE = 32768;  // 4KB
    constexpr int64_t ELEM_ALIGN_FACTOR = 512;
    int64_t usedCoreNum = 1;
    if (totalNum > 0) {
        usedCoreNum = (totalNum * dtypeSize * 8 + MIN_TILING_BITS_SIZE_PER_CORE - 1) /
                      MIN_TILING_BITS_SIZE_PER_CORE;
        if (usedCoreNum > coreNum) {
            usedCoreNum = coreNum;
        }
        if (usedCoreNum < 1) {
            usedCoreNum = 1;
        }
    }
    tiling->totalNum = totalNum;
    if (totalNum > 0) {
        tiling->blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), ELEM_ALIGN_FACTOR);
    } else {
        tiling->blockFactor = 1;
    }
    int64_t blockNum = (totalNum > 0) ? CeilDiv(totalNum, tiling->blockFactor) : 1;
    if (blockNum < 1) {
        blockNum = 1;
    }

    // ---------- 3. UB 切分：1 输入 + 1 输出、双缓冲 → 4 份，按 256B 对齐 ----------
    constexpr int64_t BUFFER_TENSOR_COUNT = 4;
    const int64_t alignFactor = 256 / dtypeSize;
    int64_t maxElemNum = static_cast<int64_t>(ubSize) / (BUFFER_TENSOR_COUNT * dtypeSize);
    tiling->ubFactor = FloorAlign(maxElemNum, alignFactor);
    if (tiling->ubFactor < alignFactor) {
        tiling->ubFactor = alignFactor;
    }

    context->SetBlockDim(static_cast<uint32_t>(blockNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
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
