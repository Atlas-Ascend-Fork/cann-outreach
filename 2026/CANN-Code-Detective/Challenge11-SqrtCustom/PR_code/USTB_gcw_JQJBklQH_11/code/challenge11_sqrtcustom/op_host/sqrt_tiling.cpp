/*!
 * \file sqrt_tiling.cpp
 * \brief Sqrt 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/sqrt_tiling_data.h"
#include "../op_kernel/sqrt_tiling_key.h"

#include <algorithm>

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
// 以下两个常量需与 op_kernel/sqrt.h 保持一致
constexpr int64_t BUFFER_NUM = 2;       // 每队列双缓冲
constexpr int64_t QUEUE_NUM = 2;        // 输入/输出两个队列
constexpr int64_t BLOCK_BYTE_SIZE = 32; // UB 搬运 32 字节对齐粒度
// Ascend910B 的 UB 共 256KB，其中系统预留 64KB，用户可用 192KB
constexpr int64_t SYSTEM_RESERVED_UB_SIZE = 64 * 1024;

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

static ge::graphStatus SqrtTilingFunc(gert::TilingContext* context)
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

    SqrtTilingData* tiling = context->GetTilingData<SqrtTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 按 dtype 决定元素大小与 32 字节对齐的最小元素数（保证 DataCopy 搬运粒度合法）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType inputDtype = inputDesc->GetDataType();
    const bool isHalfDtype = (inputDtype == ge::DT_FLOAT16 || inputDtype == ge::DT_BF16);
    const int64_t dtypeSize = isHalfDtype ? INT64_C(2) : INT64_C(4);
    const int64_t alignNum = BLOCK_BYTE_SIZE / dtypeSize;

    // 输入 shape 逐维相乘得到总元素数
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    int64_t totalNum = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalNum *= xShape->GetStorageShape().GetDim(i);
    }

    const uint64_t tilingKey = isHalfDtype
        ? GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_1);

    if (totalNum == 0) {
        // 空输入：无需切分，1 个核空跑
        tiling->totalNum = 0;
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 多核切分：每核元素数向上对齐到 32 字节块（末核由 kernel 侧按剩余量截断）
    const int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignNum);
    const int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);

    // UB 切分：输入/输出共 QUEUE_NUM 个队列、每队列 BUFFER_NUM 个 buffer，一次循环搬运的元素数
    // 按 910B 用户可用 UB（总量减系统预留）折算，避免 InitBuffer 超限
    const int64_t usableUbSize = ubSize > static_cast<uint64_t>(SYSTEM_RESERVED_UB_SIZE)
        ? static_cast<int64_t>(ubSize) - SYSTEM_RESERVED_UB_SIZE
        : static_cast<int64_t>(ubSize);
    const int64_t maxUbElems = FloorAlign(usableUbSize / (QUEUE_NUM * BUFFER_NUM * dtypeSize), alignNum);
    const int64_t ubFactor = std::min(blockFactor, std::max(maxUbElems, alignNum));

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSqrt([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SqrtCompileInfo {};

IMPL_OP_OPTILING(Sqrt).Tiling(SqrtTilingFunc).TilingParse<SqrtCompileInfo>(TilingParseForSqrt);

} // namespace optiling
