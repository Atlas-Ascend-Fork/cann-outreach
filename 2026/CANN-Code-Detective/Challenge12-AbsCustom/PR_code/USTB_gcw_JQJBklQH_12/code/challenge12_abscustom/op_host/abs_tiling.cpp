/*!
 * \file abs_tiling.cpp
 * \brief Abs 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/abs_tiling_data.h"
#include "../op_kernel/abs_tiling_key.h"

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
// 910B 平台 TPipe 可分配的 UB 上限为 192KB（UB 总容量 256KB，其中 64KB 为系统保留）
constexpr int64_t MAX_USABLE_UB_SIZE = 192 * 1024;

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

static ge::graphStatus AbsTilingFunc(gert::TilingContext* context)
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

    // 读取输入 shape 与 dtype，计算总元素个数（标量输入按 1 个元素处理）
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape inShape = EnsureNotScalar(inputShape->GetOriginShape());
    const int64_t totalNum = inShape.GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType inputDataType = inputDesc->GetDataType();
    const bool isHalfDtype = inputDataType == ge::DT_FLOAT16 || inputDataType == ge::DT_BF16;
    const int64_t dtypeSize = isHalfDtype ? 2 : TYPE_SIZE;

    // UB 数据搬运的最小对齐单位为 32 字节，换算成元素个数（float32: 8，float16: 16）
    const int64_t ubBlockBytes = static_cast<int64_t>(GetUbBlockSize(context));
    const int64_t alignElem = std::max(ubBlockBytes / dtypeSize, static_cast<int64_t>(1));

    // 核间切分：数据量较小时仅使用单核，避免多核调度开销
    int64_t blockDim = 1;
    int64_t blockFactor = totalNum;
    if (totalNum > MIN_SPLIT_THRESHOLD && coreNum > 1) {
        // 每个核至少处理 MIN_SPLIT_THRESHOLD 个元素，避免切分过碎
        const int64_t usedCoreNum = std::min(coreNum, CeilDiv(totalNum, MIN_SPLIT_THRESHOLD));
        blockDim = usedCoreNum;
        blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), alignElem);
    }

    // 核内切分：输入/输出队列各 BUFFER_NUM 个 buffer 共享 UB 空间
    constexpr int64_t ubQueueBufferNum = 4;  // BUFFER_NUM(2) * (输入队列 + 输出队列)，与 op_kernel/abs.h 保持一致
    const int64_t usableUbSize = std::min(static_cast<int64_t>(ubSize), MAX_USABLE_UB_SIZE);
    const int64_t maxUbElem = usableUbSize / dtypeSize / ubQueueBufferNum;
    int64_t ubFactor = std::min(blockFactor, FloorAlign(maxUbElem, alignElem));
    if (ubFactor <= 0) {
        // 空张量或 UB 极小时兜底，保证 kernel 侧 InitBuffer 有合法长度
        ubFactor = alignElem;
    }

    AbsTilingData* tiling = context->GetTilingData<AbsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 设置 tiling 数据
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (isHalfDtype) {
        tilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAbs([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AbsCompileInfo {};

IMPL_OP_OPTILING(Abs).Tiling(AbsTilingFunc).TilingParse<AbsCompileInfo>(TilingParseForAbs);

} // namespace optiling
