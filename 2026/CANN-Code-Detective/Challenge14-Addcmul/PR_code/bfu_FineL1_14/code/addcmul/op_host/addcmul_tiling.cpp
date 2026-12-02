/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint32_t INPUT_QUEUE_NUM = 3U;
constexpr uint32_t OUTPUT_QUEUE_NUM = 1U;
constexpr uint32_t QUEUE_NUM = INPUT_QUEUE_NUM + OUTPUT_QUEUE_NUM;
constexpr uint32_t BUFFER_NUM = 2U;
constexpr uint64_t UB_USABLE_PERCENT = 80U;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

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

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const int64_t totalNum = inputShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "input tensor is empty"), return ge::GRAPH_FAILED);

    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    for (size_t inputIndex = 1; inputIndex < 3; ++inputIndex) {
        const auto* otherDesc = context->GetInputDesc(inputIndex);
        OP_CHECK_NULL_WITH_CONTEXT(context, otherDesc);
        OP_CHECK_IF(
            otherDesc->GetDataType() != inputDesc->GetDataType(),
            OP_LOGE(context, "All Addcmul inputs must have the same data type"),
            return ge::GRAPH_FAILED);
    }

    int64_t typeSize = 0;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16) {
        typeSize = 2;
    } else if (inputDesc->GetDataType() == ge::DT_FLOAT) {
        typeSize = 4;
    } else {
        OP_LOGE(context, "Addcmul only supports float16 and float32");
        return ge::GRAPH_FAILED;
    }

    // value 是本算子的第一个（也是唯一一个）属性，随 tiling 数据传到 AI Core。
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* valuePtr = attrs->GetFloat(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, valuePtr);

    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // DataCopy 的搬运粒度为 32B。使每个 block/tile 的起始偏移和长度按 DataBlock 对齐，
    // 这样本题固定的 (8, 2048) 输入在 float16/float32 下均可使用连续 DataCopy。
    const int64_t alignElems = static_cast<int64_t>(GetUbBlockSize(context)) / typeSize;
    const int64_t minBlockFactor = CeilDiv(totalNum, coreNum);
    int64_t blockFactor = CeilDiv(minBlockFactor, alignElems) * alignElems;
    if (blockFactor <= 0) {
        blockFactor = alignElems;
    }
    const int64_t blockDim = CeilDiv(totalNum, blockFactor);

    // 三路输入队列加一路输出队列，均开启双缓冲；预留 20% UB 给运行时和对齐开销。
    const uint64_t usableUbSize = ubSize * UB_USABLE_PERCENT / 100U;
    uint64_t bytesPerElement = static_cast<uint64_t>(typeSize) * QUEUE_NUM * BUFFER_NUM;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16) {
        // half 路径额外申请四个 FP32 临时区。
        bytesPerElement += 4U * sizeof(float);
    } else {
        // float32 路径额外申请一个临时区。
        bytesPerElement += sizeof(float);
    }
    const uint64_t maxTileElements = usableUbSize / bytesPerElement;
    int64_t ubFactor = static_cast<int64_t>(maxTileElements);
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }
    ubFactor = (ubFactor / alignElems) * alignElems;
    if (ubFactor <= 0) {
        OP_LOGE(context, "UB size is too small for one aligned tile");
        return ge::GRAPH_FAILED;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->value = *valuePtr;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    uint64_t tilingKey = 0;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
