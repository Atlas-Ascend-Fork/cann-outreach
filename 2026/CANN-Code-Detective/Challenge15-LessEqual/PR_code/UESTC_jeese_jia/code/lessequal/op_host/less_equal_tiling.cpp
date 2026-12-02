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

const uint32_t BLOCK_DIM = 64; // 910B 单 die 的 AIV 核数，尽量提高并行度
// 单 tile 元素数上限：按 float 输入估算 UB 占用约 30KB，远小于 910B 的 192KB UB
const uint32_t MAX_TILE_LENGTH = 2048;

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    // 根据输入 dtype 选择模板实例（float -> 0，float16 -> 1）
    auto inputDesc = context->GetInputDesc(0);
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    // 输入 shape 逐维相乘得到总元素数（两个输入同形状，取一个即可）
    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    int32_t dataSize = 1;
    for (size_t i = 0; i < x1Shape->GetStorageShape().GetDimNum(); i++) {
        dataSize *= x1Shape->GetStorageShape().GetDim(i);
    }
    tiling->totalLength = dataSize;
    // 每核分块数随输入规模增长，使单块尽量大，减少核内循环与同步次数
    uint32_t blockLength = static_cast<uint32_t>(dataSize) / BLOCK_DIM;
    uint32_t tileNum = (blockLength + MAX_TILE_LENGTH - 1) / MAX_TILE_LENGTH;
    tiling->tileNum = tileNum == 0 ? 1 : tileNum;

    // 配置启动核数与 workspace
    context->SetBlockDim(BLOCK_DIM);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
