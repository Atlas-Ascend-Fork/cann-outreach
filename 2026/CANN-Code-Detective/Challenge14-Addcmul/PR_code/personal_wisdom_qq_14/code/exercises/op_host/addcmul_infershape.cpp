/*!
 * \file addcmul_infershape.cpp
 * \brief Addcmul 形状推导（wisdom_qq 独立实现）
 *
 * y 与第 0 输入 input 同形；输入 shape 缺失时显式失败——
 * 返回成功会让框架按空 shape 分配输出，而 kernel 仍按真实
 * 元素数写入，属于越界写隐患。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
namespace {

ge::graphStatus PropagateInput0(gert::InferShapeContext* ctx)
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

IMPL_OP_INFERSHAPE(Addcmul).InferShape(PropagateInput0);

}  // namespace ops
