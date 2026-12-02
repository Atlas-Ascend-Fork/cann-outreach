/*!
 * \file sqrt_infershape.cpp
 * \brief Sqrt 形状推导（wisdom_qq 独立实现）
 *
 * 逐元素算子：y 与 x 同形。输入缺失时显式失败，
 * 不允许"跳过赋值但返回成功"的路径——那会让框架按空 shape
 * 分配输出而 kernel 仍按真实元素数写入。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
namespace {

ge::graphStatus CopyXShapeToY(gert::InferShapeContext* ctx)
{
    const gert::Shape* from = ctx->GetInputShape(0);
    if (from == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* to = ctx->GetOutputShape(0);
    if (to == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *to = *from;
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(Sqrt).InferShape(CopyXShapeToY);

}  // namespace ops
