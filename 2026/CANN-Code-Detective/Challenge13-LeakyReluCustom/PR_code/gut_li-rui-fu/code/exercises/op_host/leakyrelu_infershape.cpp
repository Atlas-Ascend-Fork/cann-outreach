/*!
 * \file leakyrelu_infershape.cpp
 * \brief Leakyrelu 算子形状推导实现
 *
 * 单输入单输出：y 与 x 同 shape。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeLeakyrelu(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("Leakyrelu", "infer shape failed: context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        OP_LOGE(context, "Leakyrelu infer shape failed: input shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        OP_LOGE(context, "Leakyrelu infer shape failed: output shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    *outputShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Leakyrelu).InferShape(InferShapeLeakyrelu);

} // namespace ops
