/*!
 * \file sqrt_tiling.cpp
 * \brief Sqrt tiling 计算（wisdom_qq 独立实现）
 *
 * 切分策略（与常见 ceil+AlignUp 方案不同）：
 *   1) 核数按"单核目标工作量"上限递减选取；
 *   2) 单核跨度先向下对齐到 64B 粒度（末核承担不完整粒度块），
 *      若对齐导致所需核数超出平台核数，则回退为向上对齐；
 *   3) tile 上限由平台 UB 实际容量折算（预留双队列×双缓冲的预算），
 *      而非固定常量。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/sqrt_tiling_data.h"
#include "../op_kernel/sqrt_tiling_key.h"

namespace optiling {

constexpr int64_t WORKLOAD_PER_CORE = 32768;  /* 单核目标工作量（元素数） */

static ge::graphStatus FetchPlatform(gert::TilingContext* context, uint64_t& ubBytes, int64_t& aivCount)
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

static ge::graphStatus SqrtTilingFunc(gert::TilingContext* context)
{
    auto desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    const bool isHalf = (desc->GetDataType() == ge::DT_FLOAT16);
    /* dtype -> tilingKey：模板维度只有 DT_X，直接按 dtype 枚举值编码 */
    uint32_t dtSel = static_cast<uint32_t>(desc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, dtSel);

    uint64_t ubBytes = 0;
    int64_t aivCount = 0;
    OP_CHECK_IF(FetchPlatform(context, ubBytes, aivCount) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "FetchPlatform failed"), return ge::GRAPH_FAILED);

    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = 0;

    SqrtTilingData* td = context->GetTilingData<SqrtTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape dims = xShape->GetStorageShape();
    if (dims.GetDimNum() == 0) {
        dims = gert::Shape({1});  /* 标量输入按 1 元素处理 */
    }
    int64_t total = 1;
    for (size_t i = 0; i < dims.GetDimNum(); i++) {
        total *= dims.GetDim(i);
    }

    /* 搬运粒度：64B 对齐（fp32 16 元素 / fp16 32 元素），与 kernel 整 tile 判定一致 */
    const int64_t gran = isHalf ? 32 : 16;
    /* UB 折算：预留 16 倍 tile 字节预算（2 队列 × 2 缓冲 × 2 倍裕量） */
    const int64_t capElems = static_cast<int64_t>(ubBytes) / (16LL * (isHalf ? 2 : 4));

    if (total <= 0) {
        /* 空张量：下发粒度大小的哑窗口，kernel 侧按 numElems=0 空转 */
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
    span = span / gran * gran;              /* 先向下对齐，末核兜不完整粒度块 */
    if (span < gran) {
        span = gran;
    }
    int64_t realCores = (total + span - 1) / span;
    if (realCores > aivCount) {
        /* 向下对齐挤压出的核数缺口：改向上对齐，保证每核窗口不超平台核数 */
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

static ge::graphStatus SqrtTilingParse([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SqrtHostInfo {};

IMPL_OP_OPTILING(Sqrt).Tiling(SqrtTilingFunc).TilingParse<SqrtHostInfo>(SqrtTilingParse);

}  // namespace optiling
