/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现（wisdom_qq 独立实现）
 *
 * 切分策略：单核目标工作量 32768 → 窗口向下对齐 256 元素粒度
 * （Compare/Select/Cast 的 count 对齐粒度，同时覆盖 bool 输出 32B 对齐）
 * → 越限回退向上对齐 → tile 按 UB 实际容量折算。
 * x1/x2 元素数必须一致（逐元素比较不支持广播）。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t WORKLOAD_PER_CORE = 32768;
constexpr int64_t GRAN = 256; /* 元素粒度：Compare/Select/Cast count 的 256 元素对齐 */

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

/* 逐维相乘求元素数（负数回绕防护） */
static int64_t CountElems(const gert::Shape& dims)
{
    int64_t n = 1;
    for (size_t i = 0; i < dims.GetDimNum(); i++) {
        n *= dims.GetDim(i);
    }
    return n;
}

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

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

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    /* x1/x2 元素数一致校验（逐元素比较，不支持广播） */
    const gert::StorageShape* sh1 = context->GetInputShape(0);
    const gert::StorageShape* sh2 = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, sh1);
    OP_CHECK_NULL_WITH_CONTEXT(context, sh2);
    gert::Shape dims1 = EnsureNotScalar(sh1->GetStorageShape());
    gert::Shape dims2 = EnsureNotScalar(sh2->GetStorageShape());
    int64_t total1 = CountElems(dims1);
    int64_t total2 = CountElems(dims2);
    OP_CHECK_IF(total1 < 0 || total2 < 0, OP_LOGE(context, "element count overflow"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(total1 != total2, OP_LOGE(context, "x1/x2 element counts differ"),
                return ge::GRAPH_FAILED);
    const int64_t total = total1;

    if (total <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = static_cast<int64_t>(GRAN);
        tiling->ubFactor = static_cast<int64_t>(GRAN);
        context->SetBlockDim(1);
        uint64_t tilingKey;
        if (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16) {
            tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0);
        } else {
            tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
        }
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    /* 窗口切分：单核目标工作量 → 向下对齐粒度 → 越限回退向上对齐 */
    int64_t cores = (total + WORKLOAD_PER_CORE - 1) / WORKLOAD_PER_CORE;
    if (cores > coreNum) {
        cores = coreNum;
    }
    if (cores < 1) {
        cores = 1;
    }
    int64_t span = (total + cores - 1) / cores;
    span = span / GRAN * GRAN;
    if (span < GRAN) {
        span = GRAN;
    }
    int64_t realCores = (total + span - 1) / span;
    if (realCores > coreNum) {
        span = ((total + coreNum - 1) / coreNum + GRAN - 1) / GRAN * GRAN;
        realCores = (total + span - 1) / span;
    }

    /* tile 上限：UB 容量折算（双缓冲 2 条 T 输入队列 + 1 条 bool 输出
     * 队列 + mask/one/zero 三个 TBuf，字节预算取 16×sizeof(T) 覆盖
     * fp16/fp32 两档，含 mask 展开与常量张量的裕量） */
    const bool isHalf = (inputDesc->GetDataType() == ge::DT_FLOAT16);
    int64_t capElems = static_cast<int64_t>(ubSize) / (16LL * (isHalf ? 2 : 4));
    int64_t tile = (span < capElems) ? span : capElems;
    tile = tile / GRAN * GRAN;
    if (tile < GRAN) {
        tile = GRAN;
    }

    tiling->totalNum = total;
    tiling->blockFactor = span;
    tiling->ubFactor = tile;
    context->SetBlockDim(realCores);

    /* 根据输入 dtype 选择 tilingKey */
    uint64_t tilingKey;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
    }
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
