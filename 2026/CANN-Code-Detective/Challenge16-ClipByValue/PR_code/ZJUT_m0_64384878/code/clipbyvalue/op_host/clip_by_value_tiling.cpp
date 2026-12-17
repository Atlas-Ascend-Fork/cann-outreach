/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

constexpr uint32_t TILE_NUM = 8U;

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    // 1. 获取输入 dtype，按模板参数选择 tilingKey（float16 -> MODE_0，float -> MODE_1）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    uint64_t tilingKey = (dtype == ge::DT_FLOAT16) ?
        GET_TPL_TILING_KEY(CLIP_BY_VALUE_TPL_SCH_MODE_0) :
        GET_TPL_TILING_KEY(CLIP_BY_VALUE_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);

    // 2. 输入 shape 逐维相乘得到总元素数（三个输入同形状，取 x 即可）
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    int64_t totalNum = xShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "ClipByValue: invalid input shape size"),
                return ge::GRAPH_FAILED);

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalLength = static_cast<uint32_t>(totalNum);
    tiling->tileNum = TILE_NUM;

    // 3. 配置启动核数与 workspace 大小（本算子无需额外 workspace）
    context->SetBlockDim(8U);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
