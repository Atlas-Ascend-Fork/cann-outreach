/**
 * add_custom 算子 Host 侧实现
 * 包括：Shape 推导、Tiling 计算与算子注册。
 */
#include "add_custom_tiling.h"

#include <numeric>

#include "register/op_def_registry.h"
#include "tiling/platform/platform.h"

using namespace ge;

namespace ops {

/**
 * Shape 推导：z 的 Shape 与输入 x 一致（x、y 均为 [N2, N1]）
 */
static graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return GRAPH_FAILED;
    }
    gert::Shape *zShape = context->GetOutputShape(0);
    if (zShape == nullptr) {
        return GRAPH_FAILED;
    }
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

} // namespace ops

namespace optiling {

/**
 * Tiling 计算：
 * 1. 将 [N2, N1] 展平为总长度 totalLength = N2 * N1；
 * 2. 单核处理（BLOCK_DIM = 1），核内再切分为 tileNum 个分片。
 */
static graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return GRAPH_FAILED;
    }
    uint32_t totalLength = 1;
    for (auto i = 0; i < xShape->GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(xShape->GetDim(i));
    }

    constexpr uint32_t BLOCK_DIM = 1;   // 使用的 AI Core 个数
    constexpr uint32_t TILE_NUM = 8;    // 核内分片数

    context->SetBlockDim(BLOCK_DIM);

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(0);

    return GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

IMPL_OP(AddCustom)
    .InferShape(InferShapeFunc)
    .Tiling(optiling::TilingFunc);

} // namespace ops
