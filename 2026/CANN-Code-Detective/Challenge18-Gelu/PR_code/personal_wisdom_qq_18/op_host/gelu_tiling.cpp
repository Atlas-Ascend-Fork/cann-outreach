/*!
 * \file gelu_tiling.cpp
 * \brief Gelu 算子 Tiling 实现（wisdom_qq 独立实现）
 *
 * 切分策略：单核目标 32768 元素（大 tile 减少 kernel 侧循环与队列调度
 * 开销），窗口与 tile 按 512 元素粒度对齐；核数按平台 AIV 数动态收敛，
 * 末核窗口按 totalNum 钳位。两队列 + 两块 VECCALC 临时缓冲，UB 预算按
 * 2 队列 × BUFFER_NUM × sizeof(T) + 2 × sizeof(T) 折算。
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
constexpr int64_t WORKLOAD_PER_CORE = 32768; /* 单核目标元素数（差异化：大 tile） */
constexpr int64_t GRAN = 512;                /* 窗口/tile 的 512 元素对齐粒度 */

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

static int64_t CountElems(const gert::Shape& dims)
{
    int64_t n = 1;
    for (size_t i = 0; i < dims.GetDimNum(); i++) {
        n *= dims.GetDim(i);
    }
    return n;
}

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
{
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    GeluTilingData* tiling = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* sh = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, sh);
    int64_t total = CountElems(EnsureNotScalar(sh->GetStorageShape()));
    OP_CHECK_IF(total < 0, OP_LOGE(context, "element count overflow"), return ge::GRAPH_FAILED);

    if (total <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = static_cast<int64_t>(GRAN);
        tiling->ubFactor = static_cast<int64_t>(GRAN);
        context->SetBlockDim(1);
        context->SetTilingKey(inputDesc->GetDataType() == ge::DT_FLOAT16
                                  ? GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0)
                                  : GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1));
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

    /* UB 预算（每元素字节）：x VECIN + y VECOUT 各 BUFFER_NUM=2
     * （共 4 块 × sizeof(T)）+ 两块 VECCALC 临时缓冲（2 块 × sizeof(T)）：
     *   fp32: 24B/元素；fp16: 12B/元素；留裕量取 32 / 20 */
    int64_t bytesPerElem = (inputDesc->GetDataType() == ge::DT_FLOAT16) ? 20 : 32;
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

    /* 根据输入 dtype 选择 tilingKey：fp16/bf16 → half 模板，否则 float 模板 */
    if (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0));
    } else {
        context->SetTilingKey(GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);

} // namespace optiling
