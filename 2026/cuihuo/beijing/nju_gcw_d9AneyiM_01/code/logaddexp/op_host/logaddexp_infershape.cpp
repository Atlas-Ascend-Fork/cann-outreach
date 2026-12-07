/*!
 * \file logaddexp_infershape.cpp
 * \brief Logaddexp 算子形状推导实现
 *
 * Logaddexp 是逐元素二元算子：
 *   z[i] = log(exp(x[i]) + exp(y[i]))
 * 因此输出 shape 与输入 shape 完全一致，Shape 推导只需将 x 的 shape
 * 透传到输出，并校验两个输入的规模是否支持逐元素计算。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

namespace {
constexpr size_t INPUT_X_INDEX = 0;
constexpr size_t INPUT_Y_INDEX = 1;
constexpr size_t OUTPUT_Z_INDEX = 0;
} // namespace

static ge::graphStatus InferShapeLogaddexp(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);

    const gert::Shape* xShape = context->GetInputShape(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* yShape = context->GetInputShape(INPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    gert::Shape* zShape = context->GetOutputShape(OUTPUT_Z_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, zShape);

    // 逐元素算子：输出与输入同 shape（标量输入保持标量）
    *zShape = *xShape;

    // 动态 shape（存在 -1 维）此时无法校验规模，跳过；-1 返回值代表未知
    const int64_t xNum = xShape->GetShapeSize();
    const int64_t yNum = yShape->GetShapeSize();
    if (xNum >= 0 && yNum >= 0 && xNum != yNum) {
        OP_LOGE(context, "Logaddexp requires elementwise inputs, but x has %ld elements and y has %ld elements",
                xNum, yNum);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Logaddexp).InferShape(InferShapeLogaddexp);

} // namespace ops
