/**
 * AddCustom 算子平台能力定义
 * 输入: x1, y1 (ND, float16)
 * 输出: z1 (ND, float16)
 */

#include "register/op_impl_registry.h"

using namespace ge;

// AddCustom 算子平台能力定义
// 输入: x1, y1 (ND, float16)
// 输出: z1 (ND, float16)

constexpr shape_shape_infer_fn_t kAddCustomShapeInferFn =
    [](ge::OpDesc& opDesc, ge::GraphHelper& helper) -> ge::graphStatus {
        // AddCustom 的输入输出 shape 直接跟随输入 x1 的 shape
        return GRAPH_SUCCESS;
    };

// 注册平台能力
namespace add_custom {

static ge::graphStatus AddCustomInferShape(const ge::OpDesc& opDesc, ge::ShapeInferContext& inferCtx)
{
    // 从输入 x1 推断输出 shape
    const ge::Shape& x1Shape = inferCtx.GetOpInputShape("x1");
    inferCtx.SetOpOutputShape("z1", x1Shape);
    return ge::GRAPH_SUCCESS;
}

}  // namespace add_custom

// 注册算子原型到平台
GE_OP_REG(
    "AddCustom",
    "add_custom",
    add_custom::AddCustomInferShape,
    nullptr,  // GetShapeRange
    nullptr,  // GetFormat
    nullptr,  // GetDataType
    nullptr,  // GetFormatRange
    nullptr   // GetDataTypeRange
);