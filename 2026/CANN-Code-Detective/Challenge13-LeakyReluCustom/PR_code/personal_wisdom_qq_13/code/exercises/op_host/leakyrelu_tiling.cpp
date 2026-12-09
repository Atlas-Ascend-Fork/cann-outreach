/*!
 * \file leakyrelu_tiling.cpp
 * \brief LeakyReLU tiling 计算（wisdom_qq 独立实现）
 *
 * 切分策略与 sqrt/abs 同源：单核目标工作量 32768 → 窗口向下对齐 64B
 * 粒度（末核兜块）→ 越限回退向上对齐 → tile 按 UB 实际容量折算。
 * 属性 negative_slope 判空校验后随 tilingData 下发。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"

namespace optiling {

constexpr int64_t WORKLOAD_PER_CORE = 32768;

static ge::graphStatus ProbePlatform(gert::TilingContext* context, uint64_t& ubBytes, int64_t& aivCount)
{
    fe::PlatFormInfos* pf = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, pf);
    platform_ascendc::PlatformAscendC plat(pf);
    aivCount = plat.GetCoreNumAiv();
    OP_CHECK_IF(aivCount <= 0, OP_LOGE(context, "no AIV core"), return ge::GRAPH_FAILED);
    plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    OP_CHECK_IF(ubBytes == 0, OP_LOGE(context, "UB size is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
{
    auto desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    const bool isHalf = (desc->GetDataType() == ge::DT_FLOAT16);
    uint32_t dtSel = static_cast<uint32_t>(desc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, dtSel);

    /* 属性 negative_slope（float，必选）：判空后写入 tilingData */
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto slopePtr = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, slopePtr);

    uint64_t ubBytes = 0;
    int64_t aivCount = 0;
    OP_CHECK_IF(ProbePlatform(context, ubBytes, aivCount) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ProbePlatform failed"), return ge::GRAPH_FAILED);

    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = 0;

    LeakyreluTilingData* td = context->GetTilingData<LeakyreluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);
    td->slope = *slopePtr;

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape dims = xShape->GetStorageShape();
    if (dims.GetDimNum() == 0) {
        dims = gert::Shape({1});
    }
    int64_t total = 1;
    for (size_t i = 0; i < dims.GetDimNum(); i++) {
        total *= dims.GetDim(i);
    }

    const int64_t gran = isHalf ? 32 : 16;
    const int64_t capElems = static_cast<int64_t>(ubBytes) / (16LL * (isHalf ? 2 : 4));

    if (total <= 0) {
        td->numElems = 0;
        td->coreSpan = static_cast<uint32_t>(gran);
        td->tileSpan = static_cast<uint32_t>(gran);
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    td->numElems = static_cast<uint64_t>(total);

    int64_t cores = (total + WORKLOAD_PER_CORE - 1) / WORKLOAD_PER_CORE;
    if (cores > aivCount) {
        cores = aivCount;
    }
    if (cores < 1) {
        cores = 1;
    }

    int64_t span = (total + cores - 1) / cores;
    span = span / gran * gran;
    if (span < gran) {
        span = gran;
    }
    int64_t realCores = (total + span - 1) / span;
    if (realCores > aivCount) {
        span = ((total + aivCount - 1) / aivCount + gran - 1) / gran * gran;
        realCores = (total + span - 1) / span;
    }

    int64_t tile = (span < capElems) ? span : capElems;
    tile = tile / gran * gran;
    if (tile < gran) {
        tile = gran;
    }

    td->coreSpan = static_cast<uint32_t>(span);
    td->tileSpan = static_cast<uint32_t>(tile);
    context->SetBlockDim(realCores);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LeakyreluTilingParse([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LeakyreluHostInfo {};

IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluHostInfo>(LeakyreluTilingParse);

}  // namespace optiling
