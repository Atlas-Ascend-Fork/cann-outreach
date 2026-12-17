/*!
 * \file addcmul_infershape.cpp
 * \brief Addcmul 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeAddcmul(gert::InferShapeContext* context)
{
    const gert::Shape* shapes[3] = {
        context->GetInputShape(0),
        context->GetInputShape(1),
        context->GetInputShape(2),
    };

    // F-2: 本算子不支持广播，要求三个输入 shape 完全一致。
    // 不一致时 fail fast 返回 GRAPH_FAILED，避免 kernel 按 input(0) 展平直读
    // x1/x2 造成 GM 越界读或语义不符。
    for (int64_t i = 1; i < 3; i++) {
        const gert::Shape* ref = shapes[0];
        const gert::Shape* cur = shapes[i];
        if (ref == nullptr || cur == nullptr) {
            return ge::GRAPH_FAILED;
        }
        if (ref->GetDimNum() != cur->GetDimNum() || ref->GetShapeSize() != cur->GetShapeSize()) {
            return ge::GRAPH_FAILED;
        }
        for (uint64_t d = 0; d < ref->GetDimNum(); d++) {
            if (ref->GetDim(d) != cur->GetDim(d)) {
                return ge::GRAPH_FAILED;
            }
        }
    }

    if (shapes[0] == nullptr) {
        return ge::GRAPH_FAILED;
    }

    for (size_t i = 0; i < 1; i++) {
        gert::Shape* output_shape = context->GetOutputShape(i);
        if (output_shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *output_shape = *shapes[0];
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);

} // namespace ops
