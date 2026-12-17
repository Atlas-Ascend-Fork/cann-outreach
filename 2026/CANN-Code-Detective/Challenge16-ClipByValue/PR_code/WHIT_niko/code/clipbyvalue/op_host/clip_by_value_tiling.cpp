/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 *
 * y = max(min(x, clip_value_max), clip_value_min)
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t ALIGN_NUM = 32;   // 元素对齐粒度（fp32 -> 128B / fp16 -> 64B，均为 32B 整数倍）
constexpr uint32_t TILE_NUM = 8;    // 每个核内切分的 tile 个数，与 kernel Process() 的 loopCount 对应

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

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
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

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto input_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_shape);

    // 1. 获取输入 dtype，按模板参数选择 tilingKey（float -> schMode 1 实例，float16 -> schMode 0 实例）
    auto input_desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_desc);
    const ge::DataType dtype = input_desc->GetDataType();
    for (size_t i = 1; i < 3; ++i) {
        auto desc = context->GetInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(desc->GetDataType() != dtype,
                    OP_LOGE(context, "ClipByValue requires all inputs to have the same dtype"),
                    return ge::GRAPH_FAILED);
    }
    uint64_t tilingKey = 0;
    if (dtype == ge::DT_FLOAT16) {
        // schMode 0：kernel 侧实例化为 ClipByValue<half>
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_FLOAT) {
        // schMode 1：kernel 侧实例化为 ClipByValue<float>
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1);
    } else {
        OP_LOGE(context, "ClipByValue only supports float32 / float16, got dtype %d", static_cast<int>(dtype));
        return ge::GRAPH_FAILED;
    }

    // 2. 输入 shape 逐维相乘得到总元素数（三个输入同形状，取 x 即可）
    const gert::Shape shape = input_shape->GetStorageShape();
    int64_t totalLength = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t dim = shape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "negative dim is not supported"), return ge::GRAPH_FAILED);
        totalLength *= dim;
    }
    tiling->totalLength = static_cast<uint32_t>(totalLength);

    // 每个核内固定切分为 TILE_NUM 个 tile
    tiling->tileNum = TILE_NUM;

    // 3. 配置启动核数与 workspace 大小（大 shape 多核，小 shape 单核避免空转）
    int64_t blockDim = coreNum;
    if (totalLength < coreNum * ALIGN_NUM) {
        blockDim = 1;
    }
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling