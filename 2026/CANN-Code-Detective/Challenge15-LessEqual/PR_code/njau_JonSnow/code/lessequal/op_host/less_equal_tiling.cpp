/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

// 单核只分 1 块，使每个核只发一次大粒度 DMA（搬运次数最少，固定开销占比最低）
constexpr uint32_t TILE_NUM = 1;

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    // 1. 获取输入 dtype（float16 -> MODE_0，float -> MODE_1）
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 2. 输入 shape 逐维相乘得到总元素数，写入 tilingData（两个输入同形状，取一个即可）
    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    if (x1Shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t dataSize = 1;
    for (size_t i = 0; i < x1Shape->GetStorageShape().GetDimNum(); i++) {
        dataSize *= x1Shape->GetStorageShape().GetDim(i);
    }
    tiling->totalLength = static_cast<uint32_t>(dataSize);
    tiling->tileNum = TILE_NUM;

    // 3. 配置启动核数与 workspace 大小
    // 实测（TILE_NUM=1、BUFFER_NUM=1）每核搬运粒度与耗时：8/16 核≈5.95us、2 核≈5.1us、4 核≈4.7us
    // 说明固定开销主要来自 DMA 次数而非并行度，4 核（每核 16KB/输入）为最优平衡点
    context->SetBlockDim(4);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;

    // 4. 根据输入 dtype 选择 tilingKey（与 kernel 侧 schMode 模板参数一一对应）
    uint64_t tilingKey = (inputDesc->GetDataType() == ge::DT_FLOAT16) ?
        GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0) :
        GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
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
