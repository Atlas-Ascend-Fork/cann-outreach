/*!
 * \file    relu_tiling.cpp
 * \brief   Relu 算子 Tiling 实现（host 侧）
 *
 * Tiling 计算流程：
 *   1. 获取平台信息（AIV 核数）；
 *   2. 校验输入：dtype 必须为 float16，shape 必须为 4 维；
 *   3. 计算 4D shape 各维乘积得到总元素数 totalLength；
 *   4. 计算切分 tile 总数 tileNum（每 tile 2048 个元素 = 4KB）；
 *   5. SetBlockDim 设置启动核数（不超过 tile 数）；
 *   6. 配置 workspace 大小（本算子为 0）。
 */
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"

#include "../op_kernel/relu_tiling_data.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;  ///< workspace 大小
constexpr uint32_t TILE_LEN = 2048;   ///< 每个 tile 的元素数（与 kernel 侧保持一致）

/*!
 * \brief 获取平台信息：AIV 核数
 */
static ge::graphStatus GetPlatformInfo(gert::TilingContext *context, int64_t &coreNum)
{
    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 配置 workspace 大小
 */
static ge::graphStatus GetWorkspaceSize(gert::TilingContext *context)
{
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief Relu 算子 Tiling 主入口
 */
static ge::graphStatus ReluTilingFunc(gert::TilingContext *context)
{
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    ReluTilingData *tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 获取输入 shape，要求 4 维 [N4, N3, N2, N1]
    const auto *inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape &shape = inputShape->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 4, OP_LOGE(context, "Relu only supports 4D input shape"),
                return ge::GRAPH_FAILED);

    int64_t totalLength = 1;
    for (int32_t i = 0; i < shape.GetDimNum(); ++i) {
        OP_CHECK_IF(shape.GetDim(i) <= 0, OP_LOGE(context, "shape dim is invalid"), return ge::GRAPH_FAILED);
        totalLength *= shape.GetDim(i);
    }
    OP_CHECK_IF(totalLength <= 0, OP_LOGE(context, "invalid totalLength"), return ge::GRAPH_FAILED);

    // 获取输入 dtype，仅支持 float16
    const auto *inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_IF(inputDesc->GetDataType() != ge::DT_FLOAT16,
                OP_LOGE(context, "Relu only supports float16 input"),
                return ge::GRAPH_FAILED);

    // 写入 TilingData
    tiling->totalLength = static_cast<uint32_t>(totalLength);
    tiling->tileNum = static_cast<uint32_t>((totalLength + TILE_LEN - 1) / TILE_LEN);

    // 设置启动核数：使用全部 AIV 核，且不超过 tile 总数
    uint32_t blockDim = static_cast<uint32_t>(coreNum);
    if (tiling->tileNum > 0 && blockDim > tiling->tileNum) {
        blockDim = tiling->tileNum;
    }
    context->SetBlockDim(blockDim);

    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief TilingParse（图模式标准交付件，无实际逻辑）
 */
static ge::graphStatus TilingParseForRelu([[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

struct ReluCompileInfo {};

IMPL_OP_OPTILING(Relu).Tiling(ReluTilingFunc).TilingParse(TilingParseForRelu);

} // namespace optiling
