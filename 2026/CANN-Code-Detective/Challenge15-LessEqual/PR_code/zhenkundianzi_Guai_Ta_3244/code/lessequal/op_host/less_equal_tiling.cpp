/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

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

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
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

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 1. 总元素数（x1/x2/y 同 shape，都是 (8,2048) 共 16384 个元素）
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    int64_t totalNum = inputShape->GetShape().GetShapeSize();

    // 2. 根据输入 dtype 决定 typeSize 与 tilingKey
    int64_t  typeSize  = TYPE_SIZE;                                      // 默认 float32
    uint64_t tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);   // float32 -> MODE_1

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    ge::DataType dtype = inputDesc->GetDataType();
    if (dtype == ge::DT_FLOAT16) {
        typeSize  = 2;
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0);        // float16 -> MODE_0
    } else if (dtype == ge::DT_BF16) {
        // 不支持的 dtype：显式失败，避免按 half 误算
        OP_LOGE(context, "LessEqual does not support bfloat16, dtype=%d", static_cast<int>(dtype));
        return ge::GRAPH_FAILED;
    }

    // 3. 多核切分（256 对齐，覆盖 uint8/half/float 最大 repeat）
    constexpr int64_t ALIGN_SIZE = 256;

    int64_t usedCoreNum = coreNum;
    if (totalNum > 0 && totalNum < coreNum) {
        usedCoreNum = totalNum;
    }
    if (usedCoreNum < 1) usedCoreNum = 1;

    int64_t blockFactor = (totalNum + usedCoreNum - 1) / usedCoreNum;
    blockFactor = ((blockFactor + ALIGN_SIZE - 1) / ALIGN_SIZE) * ALIGN_SIZE;
    if (blockFactor < ALIGN_SIZE) blockFactor = ALIGN_SIZE;

    usedCoreNum = (totalNum + blockFactor - 1) / blockFactor;
    if (usedCoreNum < 1) usedCoreNum = 1;
    if (usedCoreNum > coreNum) usedCoreNum = coreNum;

    // 4. UB 切分（同样 256 对齐，且不超过 blockFactor）
    int64_t bytesPerElem = 4 * typeSize + 8;
    int64_t ubFactor = static_cast<int64_t>(ubSize) * 9 / (bytesPerElem * 10);
    if (ubFactor > blockFactor) ubFactor = blockFactor;
    ubFactor = (ubFactor / ALIGN_SIZE) * ALIGN_SIZE;
    if (ubFactor < ALIGN_SIZE) ubFactor = ALIGN_SIZE;
    if (ubFactor > blockFactor) ubFactor = blockFactor;

    // 5. 写入 tiling 数据
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
