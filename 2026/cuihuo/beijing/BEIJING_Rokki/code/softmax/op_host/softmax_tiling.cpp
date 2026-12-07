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
constexpr int64_t TILE_MAX = 4096;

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

// 根据输入 dtype 选择 tilingKey：0=fp16, 1=fp32, 2=bf16
static ge::graphStatus SetTilingKeyByDtype(gert::TilingContext* context, ge::DataType dtype)
{
    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
    } else {
        OP_LOGE(context, "softmax: unsupported input dtype %d", static_cast<int32_t>(dtype));
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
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

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();

    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape& shape = inputShapePtr->GetStorageShape();
    int64_t rank = static_cast<int64_t>(shape.GetDimNum());

    // 读取属性 dim，缺省按最后一维处理；支持负数下标
    int64_t dim = -1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    if (rank == 0) { // 标量输入按 [1] 处理
        rank = 1;
    }
    if (dim < 0) {
        dim += rank;
    }
    OP_CHECK_IF(
        dim < 0 || dim >= rank,
        OP_LOGE(context, "softmax: attr dim is out of range, rank=%ld", rank),
        return ge::GRAPH_FAILED);

    int64_t outer = 1;
    int64_t axis = 1;
    int64_t inner = 1;
    if (shape.GetDimNum() > 0) {
        for (int64_t i = 0; i < dim; ++i) {
            outer *= shape.GetDim(i);
        }
        axis = shape.GetDim(dim);
        for (int64_t i = dim + 1; i < rank; ++i) {
            inner *= shape.GetDim(i);
        }
    }

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const int64_t totalNum = outer * axis * inner;
    if (totalNum <= 0) { // 空 Tensor：不需要计算
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->ubFactor = 1;
        tiling->outer = outer;
        tiling->axis = 1;
        tiling->inner = 1;
        tiling->colBlocks = 1;
        context->SetBlockDim(1);
        return SetTilingKeyByDtype(context, dtype);
    }

    // 每次 UB 循环处理的元素个数：最后一维归一化时按行切块，否则按列切块
    const int64_t typeSize = (dtype == ge::DT_FLOAT) ? 4 : 2;
    int64_t tile = (inner == 1) ? axis : inner;
    if (tile > TILE_MAX) {
        tile = TILE_MAX;
    }
    // 校验 UB 预算：3 个 fp32 工作区 + 2 个 double buffer 队列
    while (tile > 1) {
        const int64_t ubNeed = tile * (3 * 4 + 4 * typeSize) + 256;
        if (ubNeed <= static_cast<int64_t>(ubSize)) {
            break;
        }
        tile /= 2;
    }
    const int64_t colBlocks = (inner + tile - 1) / tile;
    const int64_t units = (inner == 1) ? outer : outer * colBlocks;
    const int64_t blockDim = (coreNum < units) ? coreNum : units;
    const int64_t blockFactor = (units + blockDim - 1) / blockDim;

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = tile;
    tiling->outer = outer;
    tiling->axis = axis;
    tiling->inner = inner;
    tiling->colBlocks = colBlocks;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    return SetTilingKeyByDtype(context, dtype);
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling
