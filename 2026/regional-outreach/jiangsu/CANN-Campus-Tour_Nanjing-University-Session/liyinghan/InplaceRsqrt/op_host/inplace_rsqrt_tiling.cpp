/*!
 * \file inplace_rsqrt_tiling.cpp
 * \brief InplaceRsqrt 的 Tiling 计算与注册
 *
 * 策略：
 *   1. 核切分：元素总数均分到各 AIV 核（blockFactor）；
 *   2. UB 切分：原位只需 1 份缓冲，ubFactor = UB / sizeof(half) / 双缓冲数，按 32B 对齐；
 *   3. 设置 tiling key（仅 float16 一种 schMode）。
 */
#include <cstring>

#include "log/log.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"

#include "inplace_rsqrt_tiling.h"
#include "../op_kernel/inplace_rsqrt_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;   // 原位算子不需要 sys workspace
constexpr int64_t DIMS_LIMIT = 4;      // 4 维 shape
constexpr int64_t BUFFER_NUM = 4;      // 原位：1 份数据 + 双缓冲，共 4 块 UB

/*!
 * \brief 取 shape / dtype 并做合法性校验
 */
ge::graphStatus GetShapeAttrsInfo(gert::TilingContext *context, int64_t &totalIdx, ge::DataType &dataType)
{
    const gert::StorageShape *selfShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfShape);
    OP_CHECK_IF(selfShape->GetStorageShape().GetDimNum() != DIMS_LIMIT,
                OP_LOGE(context, "InplaceRsqrt: input dim num = %zu, should be %ld",
                        selfShape->GetStorageShape().GetDimNum(), DIMS_LIMIT),
                return ge::GRAPH_FAILED);

    totalIdx = selfShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalIdx <= 0, OP_LOGE(context, "InplaceRsqrt: totalIdx <= 0"), return ge::GRAPH_FAILED);

    dataType = context->GetInputDesc(0)->GetDataType();
    OP_CHECK_IF(dataType != ge::DT_FLOAT16,
                OP_LOGE(context, "InplaceRsqrt: only support float16"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 原位算子：输入即输出，不需要额外 workspace
 */
ge::graphStatus GetWorkspaceSize(gert::TilingContext *context)
{
    size_t *workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 主 Tiling 函数
 */
static ge::graphStatus InplaceRsqrtTilingFunc(gert::TilingContext *context)
{
    // 1. 平台信息
    uint64_t ubSize = 0UL;
    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "InplaceRsqrt: coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0UL, OP_LOGE(context, "InplaceRsqrt: ubSize is 0"), return ge::GRAPH_FAILED);

    // 2. shape / dtype
    int64_t totalIdx = 0;
    ge::DataType dataType = ge::DT_FLOAT16;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "InplaceRsqrt: GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // 3. workspace
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "InplaceRsqrt: GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 4. tiling 数据
    InplaceRsqrtTilingData *tiling = context->GetTilingData<InplaceRsqrtTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(InplaceRsqrtTilingData), 0, sizeof(InplaceRsqrtTilingData)) != EOK,
                OP_LOGE(context, "InplaceRsqrt: set tiling data error"), return ge::GRAPH_FAILED);

    tiling->totalNum = totalIdx;
    tiling->blockFactor = Ops::Base::CeilDiv(totalIdx, coreNum);
    int64_t usedCoreNum = Ops::Base::CeilDiv(totalIdx, tiling->blockFactor);

    // 原位只需 1 份缓冲：ubFactor 按 UB / 2B / BUFFER_NUM 计算，并按 32B 对齐
    int64_t ubCanUse = static_cast<int64_t>(ubSize);
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);
    tiling->ubFactor = Ops::Base::FloorAlign(
        Ops::Base::FloorDiv((ubCanUse / INPLACE_RSQRT_TYPE_SIZE), BUFFER_NUM), ubBlockSize);

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 5. float16 唯一调度模式
    context->SetTilingKey(GET_TPL_TILING_KEY(INPLACE_RSQRT_SCH_MODE_FP16));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForInplaceRsqrt([[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(InplaceRsqrt)
    .Tiling(InplaceRsqrtTilingFunc)
    .TilingParse<InplaceRsqrtCompileInfo>(TilingParseForInplaceRsqrt);

}  // namespace optiling
