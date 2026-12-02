/*!
 * \file abs_infershape.cpp
 * \brief Abs 形状推导（wisdom_qq 独立实现）
 *
 * 逐元素算子：y 与 x 同形。任何一侧 shape 指针缺失都显式失败。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
namespace {

ge::graphStatus PropagateXShape(gert::InferShapeContext* ctx)
{
    const gert::Shape* src = ctx->GetInputShape(0);
    if (src == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* dst = ctx->GetOutputShape(0);
    if (dst == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *dst = *src;
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(Abs).InferShape(PropagateXShape);

}  // namespace ops
