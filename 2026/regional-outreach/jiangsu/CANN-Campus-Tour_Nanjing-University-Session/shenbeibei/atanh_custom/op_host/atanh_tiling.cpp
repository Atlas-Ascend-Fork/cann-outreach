#include "atanh_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform.h"

using namespace ge;

namespace ops {

// 单个分片最大元素个数：float32 计算缓冲共 4 份，保证不超过 UB 容量
constexpr uint32_t MAX_TILE_LENGTH = 4096;
// float16 搬移对齐粒度（元素个数，16B 对齐）
constexpr uint32_t ALIGN_NUM = 8;

// Host 侧 tiling 函数：
// 采用单核（blockDim = 1）分片循环处理，向 kernel 传入总长与分片长度
static ge::graphStatus Tiling4Atanh(gert::TilingContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0)->GetShapePtr();
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t totalLength = 1;
    const size_t dimNum = inputShape->GetDimNum();
    for (size_t i = 0; i < dimNum; ++i) {
        totalLength *= static_cast<uint32_t>(inputShape->GetDim(i));
    }

    AtanhTilingData tilingData;
    tilingData.set_totalLength(totalLength);

    // tileLength 向上按 ALIGN_NUM 对齐，且不超过 MAX_TILE_LENGTH
    uint32_t tileLength = 0;
    if (totalLength >= MAX_TILE_LENGTH) {
        tileLength = MAX_TILE_LENGTH;
    } else {
        tileLength = (totalLength + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
        if (tileLength == 0) {
            tileLength = ALIGN_NUM;
        }
    }
    tilingData.set_tileLength(tileLength);

    context->SetBlockDim(1);
    context->SetTilingData(tilingData);
    return ge::GRAPH_SUCCESS;
}

} // namespace ops
