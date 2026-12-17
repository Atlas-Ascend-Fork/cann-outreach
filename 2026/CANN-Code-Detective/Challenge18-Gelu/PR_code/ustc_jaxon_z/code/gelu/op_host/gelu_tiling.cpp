/*!
 * \file gelu_tiling.cpp
 * \brief Gelu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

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

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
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

    GeluTilingData* tiling = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 1. 输入总元素数（各维度乘积）
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& shape = inputShape->GetStorageShape();
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        totalNum *= shape.GetDim(i);
    }
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "gelu input is empty"), return ge::GRAPH_FAILED);

    // 2. 输入 dtype 与 32B 对齐元素数
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dataType = inputDesc->GetDataType();
    const bool isHalfDtype = (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16);
    OP_CHECK_IF(
        !isHalfDtype && dataType != ge::DT_FLOAT,
        OP_LOGE(context, "gelu only support float32/float16, got dtype %d", static_cast<int>(dataType)),
        return ge::GRAPH_FAILED);
    const int64_t dtypeSize = isHalfDtype ? 2 : TYPE_SIZE;

    // 3. 核数与切分
    constexpr int64_t KERNEL_BUFFER_NUM = 2;
    constexpr int64_t DMA_ALIGN_BYTES = 32;
    constexpr int64_t UB_RESERVED_BYTES = 8192;
    const int64_t alignNum = DMA_ALIGN_BYTES / dtypeSize;
    OP_CHECK_IF(alignNum <= 0, OP_LOGE(context, "invalid align num %ld", alignNum), return ge::GRAPH_FAILED);

    int64_t usedCoreNum = coreNum;
    const int64_t coreNumByData = CeilDiv(totalNum, alignNum);
    if (usedCoreNum > coreNumByData) {
        usedCoreNum = coreNumByData;
    }
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }

    // UB 预算：kernel 每个 step 占用 (2 * KERNEL_BUFFER_NUM + 1) 份
    // （输入双缓冲 + 输出双缓冲 + 1 个临时 Tensor，每份大小为 ubFactor / KERNEL_BUFFER_NUM）
    const int64_t bytesPerStepGroup = (2 * KERNEL_BUFFER_NUM + 1) * dtypeSize;
    int64_t stepElemsMax = (static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES) / bytesPerStepGroup;
    stepElemsMax = (stepElemsMax / alignNum) * alignNum;
    OP_CHECK_IF(
        stepElemsMax < alignNum,
        OP_LOGE(context, "ubSize %lu is too small for gelu", ubSize),
        return ge::GRAPH_FAILED);
    const int64_t ubFactorMax = stepElemsMax * KERNEL_BUFFER_NUM;

    const int64_t blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), alignNum);
    const int64_t ubFactor = blockFactor < ubFactorMax ? blockFactor : ubFactorMax;

    // TODO: 设置 tiling 数据
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetRawTilingData());
    context->GetRawTilingData()->SetDataSize(sizeof(GeluTilingData));
    context->SetBlockDim(static_cast<uint32_t>(CeilDiv(totalNum, blockFactor)));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (isHalfDtype) {
        tilingKey = GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);

} // namespace optiling
