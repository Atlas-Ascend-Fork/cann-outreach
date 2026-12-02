#include "add_custom_tiling.h"
#include "register/op_impl_registry.h"

namespace optiling {

// 按 MAX_BLOCK_DIM 均分数据；不能整除时尾核多承担一个分片，
// 这里采用最简单的均分策略：要求总长度可被 blockDim * tileNum 整除。
static uint32_t AlignTiling(uint32_t totalLength, uint32_t &tileNum, uint32_t &blockDim)
{
    blockDim = MAX_BLOCK_DIM;
    uint32_t perCore = totalLength / blockDim;
    if (perCore == 0) { // 数据太少，单核处理
        blockDim = 1;
        perCore = totalLength;
    }
    if (perCore < tileNum) {
        tileNum = 1;
    }
    return perCore;
}

ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入 shape 为 2 维 [N2, N1]，ND 格式，按元素总数做一维切分
    gert::Shape xShape = context->GetInputShape(0)->GetOriginShape();
    uint32_t totalLength = 1;
    for (auto i = 0; i < xShape.GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(xShape.GetDim(i));
    }

    uint32_t tileNum = DEFAULT_TILE_NUM;
    uint32_t blockDim = 1;
    uint32_t perCore = AlignTiling(totalLength, tileNum, blockDim);
    if (perCore % tileNum != 0) { // 保证每片等长，device 侧无需处理尾块
        tileNum = 1;
    }

    AddCustomTilingData tiling;
    tiling.totalLength = perCore * blockDim; // 单核视角的总长度
    tiling.tileNum = tileNum;
    tiling.blockDim = blockDim;

    context->SetBlockDim(blockDim);
    AddCustomTilingData *t = context->GetRawTilingData();
    if (t == nullptr) {
        return ge::GRAPH_FAILED;
    }
    t->SetDataSize(sizeof(tiling));
    *reinterpret_cast<AddCustomTilingData *>(t->GetData()) = tiling;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
