/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue Tiling（wisdom_qq 独立实现，差异化路线）
 *
 * 差异化切分策略：单核目标 32768 元素（大 tile 减少 kernel 循环开销），
 * 窗口按 512 元素粒度对齐（放宽对齐粒度换取更少迭代）；tile 按
 * 四队列双缓冲流水线的 UB 预算折算（无临时缓冲）。x / clip_value_min /
 * clip_value_max 三输入元素数必须一致（不支持广播）。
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
constexpr int64_t WORKLOAD_PER_CORE = 32768;
constexpr int64_t GRAN = 512; /* 窗口/tile 的 512 元素对齐粒度（差异化） */

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape)
{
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

static int64_t CountElems(const gert::Shape& dims)
{
    int64_t n = 1;
    for (size_t i = 0; i < dims.GetDimNum(); i++) {
        n *= dims.GetDim(i);
    }
    return n;
}

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* sh1 = context->GetInputShape(0);
    const gert::StorageShape* sh2 = context->GetInputShape(1);
    const gert::StorageShape* sh3 = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, sh1);
    OP_CHECK_NULL_WITH_CONTEXT(context, sh2);
    OP_CHECK_NULL_WITH_CONTEXT(context, sh3);
    int64_t total1 = CountElems(EnsureNotScalar(sh1->GetStorageShape()));
    int64_t total2 = CountElems(EnsureNotScalar(sh2->GetStorageShape()));
    int64_t total3 = CountElems(EnsureNotScalar(sh3->GetStorageShape()));
    OP_CHECK_IF(total1 < 0 || total2 < 0 || total3 < 0, OP_LOGE(context, "element count overflow"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(total1 != total2 || total1 != total3,
                OP_LOGE(context, "x/clip_value_min/clip_value_max element counts differ"),
                return ge::GRAPH_FAILED);
    int64_t total = total1;

    if (total <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = static_cast<int64_t>(GRAN);
        tiling->ubFactor = static_cast<int64_t>(GRAN);
        context->SetBlockDim(1);
        context->SetTilingKey(inputDesc->GetDataType() == ge::DT_FLOAT16
                                  ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0)
                                  : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
        return ge::GRAPH_SUCCESS;
    }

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

    /* 四队列双缓冲 UB 预算（每元素字节）：三条输入队列 + 一条输出队列
     * 各 BUFFER_NUM=2，共 8 块 × sizeof(T)（无临时缓冲/TBuf）：
     *   fp32: 32B/元素；fp16: 16B/元素；留裕量取 40 / 24 */
    int64_t bytesPerElem = (inputDesc->GetDataType() == ge::DT_FLOAT16) ? 24 : 40;
    int64_t capElems = static_cast<int64_t>(ubSize) / bytesPerElem;
    int64_t tile = (span < capElems) ? span : capElems;
    tile = tile / GRAN * GRAN;
    if (tile < GRAN) {
        tile = GRAN;
    }

    tiling->totalNum = total;
    tiling->blockFactor = span;
    tiling->ubFactor = tile;
    context->SetBlockDim(realCores);
    context->SetTilingKey(inputDesc->GetDataType() == ge::DT_FLOAT16
                              ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0)
                              : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
