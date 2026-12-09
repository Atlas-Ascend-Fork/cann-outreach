/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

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

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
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

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // ---- 1. 总元素数：第 0 个输入 x 的 shape 逐维相乘 ----
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    int64_t totalNum = 1;
    for (size_t i = 0; i < inputShape->GetStorageShape().GetDimNum(); i++) {
        totalNum *= inputShape->GetStorageShape().GetDim(i);
    }
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "input tensor is empty"), return ge::GRAPH_FAILED);

    // ---- 2. dtype：只接受 float32 / float16 ----
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
        OP_LOGE(context, "ClipByValue only supports float32/float16"),
        return ge::GRAPH_FAILED);
    const bool isFloat16 = (dataType == ge::DT_FLOAT16);
    const int64_t dtypeSize = isFloat16 ? 2 : 4;

    // ---- 3. blockFactor / ubFactor ----
    constexpr int64_t DMA_ALIGN_BYTES = 32;
    const int64_t alignNum = DMA_ALIGN_BYTES / dtypeSize;
    OP_CHECK_IF(alignNum <= 0, OP_LOGE(context, "invalid align unit"), return ge::GRAPH_FAILED);

    int64_t usedCoreNum = coreNum;
    const int64_t coreNumByData = (totalNum + alignNum - 1) / alignNum;
    if (usedCoreNum > coreNumByData) {
        usedCoreNum = coreNumByData;
    }
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }

    // ★ UB 预算：4 个队列 × 2 个 buffer × dtypeSize
    constexpr int64_t KERNEL_QUEUE_NUM = 4;
    constexpr int64_t KERNEL_BUFFER_NUM = 2;
    const int64_t bytesPerElement = KERNEL_QUEUE_NUM * KERNEL_BUFFER_NUM * dtypeSize;
    constexpr int64_t UB_RESERVED_BYTES = 8192;
    int64_t ubFactorMax = (static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES) / bytesPerElement;
    ubFactorMax = (ubFactorMax / alignNum) * alignNum;
    OP_CHECK_IF(
        ubFactorMax < alignNum,
        OP_LOGE(context, "ubSize is too small for ClipByValue tiling"),
        return ge::GRAPH_FAILED);

    const int64_t blockFactor = (( (totalNum + usedCoreNum - 1) / usedCoreNum + alignNum - 1) / alignNum) * alignNum;
    const int64_t ubFactor = blockFactor < ubFactorMax ? blockFactor : ubFactorMax;

    // ---- 4. 设置 tiling 数据 ----
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->GetRawTilingData()->SetDataSize(sizeof(ClipByValueTilingData));

    // ---- 5. 设置核数 ----
    context->SetBlockDim(static_cast<uint32_t>((totalNum + blockFactor - 1) / blockFactor));

    // ---- 6. 选择 tilingKey：0 -> float16，1 -> float32 ----
    uint64_t tilingKey;
    if (isFloat16) {
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
