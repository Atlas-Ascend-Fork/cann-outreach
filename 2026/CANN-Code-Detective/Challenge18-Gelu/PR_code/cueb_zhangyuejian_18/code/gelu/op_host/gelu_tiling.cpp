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

constexpr int64_t ALIGN_BYTES = 32;
// kernel 静态 UB 排布：x | y | 3 块 fp32 工作区，fp32 每元素 20B、fp16 每元素 16B；
// 按 4096 元素封顶（fp32 80KB），910B 的 192KB UB 放得下还有富余
constexpr int64_t UB_TILE_MAX_ELEMS = 4096;
// 16384 元素按 8 核切，每核 2048 个元素，搬运和计算刚好摊平
constexpr int64_t PREFERRED_CORES = 4;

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
    currentWorkspace[0] = 0U;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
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

    GeluTilingData* tiling = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT,
        OP_LOGE(context, "Gelu only supports float16 and float32"),
        return ge::GRAPH_FAILED);

    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& shape = EnsureNotScalar(inputShape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        totalNum *= shape.GetDim(i);
    }
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "shape has negative dim"), return ge::GRAPH_FAILED);

    const int64_t typeSize = (dtype == ge::DT_FLOAT16) ? 2 : 4;
    const int64_t alignElems = ALIGN_BYTES / typeSize;

    // 切核：优先 8 核；形状小就按元素数收着开核，blockFactor 按 32B 对齐
    int64_t wantCores = PREFERRED_CORES < coreNum ? PREFERRED_CORES : coreNum;
    if (totalNum < wantCores) {
        wantCores = totalNum > 0 ? totalNum : 1;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, wantCores), alignElems);
    if (blockFactor < alignElems) {
        blockFactor = alignElems;
    }

    // 单核数据量超过 UB 上限时由 kernel 分块循环，ubFactor 保持 32B 对齐
    int64_t ubFactor = blockFactor < UB_TILE_MAX_ELEMS ? blockFactor : UB_TILE_MAX_ELEMS;
    ubFactor = ubFactor / alignElems * alignElems;
    if (ubFactor < alignElems) {
        ubFactor = alignElems;
    }
    const uint64_t bytesPerElem = static_cast<uint64_t>(2 * typeSize + 12);
    OP_CHECK_IF(static_cast<uint64_t>(ubFactor) * bytesPerElem > ubSize,
        OP_LOGE(context, "ubFactor exceeds UB size"),
        return ge::GRAPH_FAILED);

    int64_t blockNum = (totalNum > 0) ? CeilDiv(totalNum, blockFactor) : 1;
    if (blockNum < 1) {
        blockNum = 1;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->GetRawTilingData()->SetDataSize(sizeof(GeluTilingData));

    context->SetBlockDim(static_cast<uint32_t>(blockNum));

    // 根据输入 dtype 选择 tilingKey：fp16 走 MODE_0，fp32 走 MODE_1
    const uint64_t tilingKey = (dtype == ge::DT_FLOAT16)
        ? GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1);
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