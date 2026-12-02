#include <cstdint>
#include "register/tiling.h"
#include "add_custom_tiling.h"

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 输入形状：2 维 [N2, N1]
    auto shape = context->GetInputShape(0)->GetStorageShape();
    uint32_t totalLength = 1;
    for (auto dim : shape) {
        totalLength *= static_cast<uint32_t>(dim);
    }

    constexpr uint32_t NUM_PER_TILE = 8192; // 每个 tile 处理的元素数
    uint32_t tileNum = (totalLength + NUM_PER_TILE - 1) / NUM_PER_TILE;

    AddCustomTilingData* tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = tileNum;
    tiling->tileLength = NUM_PER_TILE;
    tiling->tailLength = totalLength - (tileNum - 1) * NUM_PER_TILE;

    // 设置核内并行度
    context->SetBlockDim(1);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {
static ge::graphStatus InferShapeFunc(gert::InferShapeContext* context)
{
    context->SetOutputShape(0, context->GetInputShape(0));
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

using namespace ge;
using namespace optiling;

// 注册算子
namespace ops {
static ge::OpDefRegistry reg([](ge::OpDefHolder& holder) {
    auto op = holder.Declare("AddCustom")
                  .Input("x", ge::TensorDesc({ge::ND}, ge::DT_FLOAT16, ge::TensorDesc::REAL_SHAPE))
                  .Input("y", ge::TensorDesc({ge::ND}, ge::DT_FLOAT16, ge::TensorDesc::REAL_SHAPE))
                  .Output("z", ge::TensorDesc({ge::ND}, ge::DT_FLOAT16, ge::TensorDesc::REAL_SHAPE))
                  .InferShape(InferShapeFunc)
                  .Tiling(TilingFunc);
    (void)op;
    return ge::GRAPH_SUCCESS;
});
} // namespace ops
