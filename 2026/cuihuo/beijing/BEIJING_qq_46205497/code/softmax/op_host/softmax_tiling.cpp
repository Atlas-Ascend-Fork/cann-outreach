/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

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

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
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

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 解析 softmax 轴，把张量等价成 outerSize x axisSize x innerSize
    const gert::StorageShape* xStorageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorageShape);
    const gert::Shape* xShape = &xStorageShape->GetOriginShape();
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimPtr);

    int64_t dimNum = static_cast<int64_t>(xShape->GetDimNum());
    int64_t dim = *dimPtr;
    if (dim < 0) {
        dim += dimNum;
    }
    OP_CHECK_IF(
        dim < 0 || dim >= dimNum, OP_LOGE(context, "invalid dim: %ld, dimNum: %ld", dim, dimNum),
        return ge::GRAPH_FAILED);

    int64_t outerSize = 1;
    int64_t innerSize = 1;
    for (int64_t i = 0; i < dim; ++i) {
        outerSize *= xShape->GetDim(i);
    }
    int64_t axisSize = xShape->GetDim(dim);
    for (int64_t i = dim + 1; i < dimNum; ++i) {
        innerSize *= xShape->GetDim(i);
    }

    int64_t totalNum = outerSize * axisSize * innerSize;
    int64_t lineCount = outerSize * innerSize;

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    int64_t typeBytes = (inputDesc->GetDataType() == ge::DT_FLOAT) ? 4 : 2;

    int64_t innerTile = 1;
    int64_t axisChunk = 1;
    int64_t workCount = lineCount;
    if (innerSize > 1) {
        // inner 方向切 tile；tile 数作为分核单位，axis 方向按 UB 容量分块流式处理
        innerTile = innerSize < 256 ? innerSize : 256;
        int64_t numInnerTiles = (innerSize + innerTile - 1) / innerTile;
        workCount = outerSize * numInnerTiles;

        // 910B 单核 UB 为 192KB，给 TPipe/栈预留 64KB
        constexpr int64_t MAX_UB_SIZE = 192 * 1024;
        int64_t effectiveUb = static_cast<int64_t>(ubSize);
        if (effectiveUb > MAX_UB_SIZE) {
            effectiveUb = MAX_UB_SIZE;
        }
        int64_t budget = effectiveUb - 64 * 1024;
        if (budget < 32 * 1024) {
            budget = 32 * 1024;
        }
        int64_t perRowBytes = (4 + typeBytes) * innerTile;
        axisChunk = budget / perRowBytes;
        if (axisChunk < 1) {
            axisChunk = 1;
        }
        if (axisChunk > axisSize) {
            axisChunk = axisSize;
        }
    }

    // 按工作项分核：innerSize==1 时工作项是行，否则是 inner tile
    int64_t usedCoreNum = coreNum;
    if (usedCoreNum > workCount) {
        usedCoreNum = workCount;
    }
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }
    int64_t blockFactor = (workCount + usedCoreNum - 1) / usedCoreNum;
    if (blockFactor < 1) {
        blockFactor = 1;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = axisChunk;
    tiling->outerSize = outerSize;
    tiling->axisSize = axisSize;
    tiling->innerSize = innerSize;
    tiling->innerTile = innerTile;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey：0=fp16, 1=fp32, 2=bf16
    uint64_t tilingKey;
    if (inputDesc->GetDataType() == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
    } else if (inputDesc->GetDataType() == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling
