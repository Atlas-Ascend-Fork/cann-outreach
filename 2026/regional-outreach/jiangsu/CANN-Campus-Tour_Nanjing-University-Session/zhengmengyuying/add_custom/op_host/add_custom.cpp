#include "add_custom_tiling.h"
#include "register/op_registry.h"

namespace optiling {

constexpr uint32_t BLOCK_DIM = 1;             // 使用的核数
constexpr uint32_t TILE_NUM = 8;              // 每核循环次数上限
constexpr uint32_t BLOCK_SIZE_IN_UB = 196608; // 单次搬入UB的最大元素数（256KB / sizeof(half) / 2）

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    auto xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    TilingData tiling;
    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(xShape->GetStorageShape().GetDim(i));
    }
    tiling.set_totalLength(totalLength);
    context->SetBlockDim(BLOCK_DIM);

    uint32_t tileNum = (totalLength + BLOCK_SIZE_IN_UB - 1) / BLOCK_SIZE_IN_UB;
    if (tileNum > TILE_NUM) {
        tileNum = TILE_NUM;
    }
    tiling.set_tileNum(tileNum);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
// 算子注册：输入 x、y，输出 z，均为 float16，ND 格式
REG_OP(AddCustom)
    .Input("x")
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
    .Input("y")
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
    .Output("z")
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND});

REG_OP_TILING_FUNC(AddCustom, optiling::TilingFunc);
} // namespace ops
