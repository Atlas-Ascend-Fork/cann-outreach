/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 *
 * 切分策略：
 *   1. 对齐单位：Compare 在 910B 上要求 count 个元素占 256 字节对齐（fp32 64 元素 / fp16 128 元素），
 *      因此 blockFactor 与 ubFactor 均以 256/dtypeSize 为对齐粒度；
 *   2. 多核切分：blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignElems)，
 *      usedCoreNum = CeilDiv(totalNum, blockFactor)（<= coreNum）；
 *   3. 核内 UB 切分：ubFactor = min((ubSize - Select 预留 8KB)/每元素字节数, blockFactor)，
 *      每元素字节数 = 2 输入队列 ×2 ×sizeof(T) + 1 输出队列 ×2 ×1B + 1bit(mask) + 2 个 half 缓冲；
 *   4. dtype 分支：float16 -> TILING_KEY_MODE_0（half kernel），float32 -> TILING_KEY_MODE_1（float kernel）；
 *   5. 契约校验：仅支持 float32/float16，x1/x2 shape 必须完全一致（无广播），否则返回 GRAPH_FAILED。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "graph/types.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

#include <cstring>

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t CMP_ALIGN_BYTES = 256;   // Compare 前 n 个数据接口的 256 字节对齐约束
constexpr int64_t SELECT_RESERVED_UB = 8192;  // Select 在 910B 上需要的临时预留 UB（保守扣除）
constexpr int64_t OUTPUT_QUEUE_BYTES = 2;  // bool 输出队列 ×2 缓冲（1B/元素）
constexpr int64_t HALF_BUF_BYTES = 4;      // resHalf + onesHalf（各 2B/元素）

static bool ShapeEqual(const gert::Shape& lhs, const gert::Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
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
    // 1. dtype 契约：仅 float32 / float16（与 OpDef DataType 白名单一致）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dataType = inputDesc->GetDataType();
    OP_CHECK_IF(dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
                OP_LOGE(context, "LessEqual only supports float32/float16, got %d", static_cast<int32_t>(dataType)),
                return ge::GRAPH_FAILED);
    const int64_t dtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(dataType));
    OP_CHECK_IF(dtypeSize <= 0, OP_LOGE(context, "invalid dtype size"), return ge::GRAPH_FAILED);
    const int64_t alignElems = CMP_ALIGN_BYTES / dtypeSize;

    // 2. shape 契约：x1/x2 必须完全一致（无广播）
    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    const gert::StorageShape* x2Shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Shape);
    OP_CHECK_IF(!ShapeEqual(x1Shape->GetStorageShape(), x2Shape->GetStorageShape()),
                OP_LOGE(context, "LessEqual requires x1/x2 to share the same shape (no broadcast)"),
                return ge::GRAPH_FAILED);
    const int64_t totalNum = x1Shape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "invalid totalNum %ld", totalNum), return ge::GRAPH_FAILED);

    // 3. 平台信息
    uint64_t ubSize = 0U;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 4. 多核切分 + 核内 UB 切分
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignElems);
    if (blockFactor <= 0) {
        blockFactor = alignElems;
    }
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
    if (usedCoreNum <= 0) {
        usedCoreNum = 1;
    }
    if (usedCoreNum > coreNum) {
        usedCoreNum = coreNum;
    }
    // 每元素字节数（以 1/8 字节为单位表示 mask 的 1bit/元素，避免浮点）
    const int64_t bytesPerElemX8 = (2 * 2 * dtypeSize + OUTPUT_QUEUE_BYTES + HALF_BUF_BYTES) * 8 + 1;
    const int64_t usableUb = static_cast<int64_t>(ubSize) - SELECT_RESERVED_UB;
    OP_CHECK_IF(usableUb <= 0, OP_LOGE(context, "ubSize %lu is too small", ubSize), return ge::GRAPH_FAILED);
    int64_t ubFactor = FloorAlign(usableUb * 8 / bytesPerElemX8, alignElems);
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }
    if (ubFactor <= 0) {
        ubFactor = alignElems;
    }

    // 5. 下发 TilingData（先清零，避免结构体填充字节进入 UT 的原始数据比对）
    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    std::memset(reinterpret_cast<void*>(tiling), 0, sizeof(LessEqualTilingData));
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    const uint64_t tilingKey = (dataType == ge::DT_FLOAT16) ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)
                                                           : GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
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
