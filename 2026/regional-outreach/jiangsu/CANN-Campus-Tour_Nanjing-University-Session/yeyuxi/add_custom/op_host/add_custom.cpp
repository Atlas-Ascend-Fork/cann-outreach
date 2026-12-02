/**
 * @file add_custom.cpp
 * @brief Host 侧实现：AddCustom 算子的 shape 推导与 tiling 计算。
 *
 * 算子功能：逐元素加法 z = x + y，x、y、z 均为 float16、ND 格式、2 维 [N2, N1]。
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace ge {

// 输出 shape 与输入 x 相同
static graphStatus InferShape(gert::InferenceContext *context)
{
    const gert::Shape *x1_shape = context->GetInputShape(0);
    gert::Shape *y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace optiling {

// 计算 tiling：张量元素总数、单核内分块次数
static graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;
    const gert::StorageShape *x1_shape = context->GetInputShape(0);
    int32_t size = 1;
    for (auto i : x1_shape->GetStorageShape()) {
        size *= i;
    }
    context->SetBlockDim(1);
    tiling.set_size(size);
    tiling.set_tileNum(8);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ops {

IMPL_OP(AddCustom)
    .InferShape(ge::InferShape)
    .Tiling(optiling::TilingFunc);

}  // namespace ops
