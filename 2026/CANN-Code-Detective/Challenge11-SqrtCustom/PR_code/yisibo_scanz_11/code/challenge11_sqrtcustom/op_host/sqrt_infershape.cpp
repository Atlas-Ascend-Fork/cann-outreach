/*!
 * \file sqrt_infershape.cpp
 * \brief Sqrt 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeSqrt(gert::InferShapeContext* context)
{
    // y = sqrt(x)：逐元素算子，输出 shape 与输入完全一致（无隐式广播）。
    // 输入 shape 缺失或输出槽位为空直接判失败，避免推导出未初始化的输出 shape
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 1; i++) {
        gert::Shape* output_shape = context->GetOutputShape(i);
        if (output_shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const gert::Shape* in_shape = context->GetInputShape(i);
        if (in_shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *output_shape = *in_shape;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Sqrt).InferShape(InferShapeSqrt);

} // namespace ops
