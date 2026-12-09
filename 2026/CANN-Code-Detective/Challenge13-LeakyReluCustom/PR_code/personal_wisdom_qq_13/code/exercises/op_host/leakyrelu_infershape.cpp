/*!
 * \file leakyrelu_infershape.cpp
 * \brief LeakyReLU 形状推导（wisdom_qq 独立实现）
 *
 * y 与 x 同形；输入 shape 缺失时显式失败，杜绝
 * "不赋值仍返回成功"导致框架按空 shape 分配输出的路径。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
namespace {

ge::graphStatus PropagateShape(gert::InferShapeContext* ctx)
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

IMPL_OP_INFERSHAPE(Leakyrelu).InferShape(PropagateShape);

}  // namespace ops
