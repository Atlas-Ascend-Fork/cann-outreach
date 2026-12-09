/*!
 * \file addcmul_infershape.cpp
 * \brief Addcmul 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

constexpr size_t ADDCMUL_INPUT_NUM = 3;
constexpr size_t ADDCMUL_OUTPUT_NUM = 1;

// 两个 shape 按 numpy 广播规则对齐（右对齐、逐维取最大值）。
// 三路输入同 shape 时，推导结果就是该 shape。
static ge::graphStatus BroadcastShape(const gert::Shape& shapeA, const gert::Shape& shapeB, gert::Shape& result)
{
    const size_t dimNumA = shapeA.GetDimNum();
    const size_t dimNumB = shapeB.GetDimNum();
    const size_t rank = (dimNumA > dimNumB) ? dimNumA : dimNumB;

    result.SetDimNum(rank);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t dimA = (i < dimNumA) ? shapeA.GetDim(dimNumA - 1 - i) : 1;
        const int64_t dimB = (i < dimNumB) ? shapeB.GetDim(dimNumB - 1 - i) : 1;
        int64_t dim = 1;
        if (dimA == dimB) {
            dim = dimA;
        } else if (dimA == 1) {
            dim = dimB;
        } else if (dimB == 1) {
            dim = dimA;
        } else if (dimA < 0 || dimB < 0) {
            dim = -1; // 动态 shape，宽度未知，交给后续推导
        } else {
            return ge::GRAPH_FAILED; // 该维不可广播
        }
        result.SetDim(rank - 1 - i, dim);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeAddcmul(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape mergedShape = *inputShape;
    for (size_t i = 1; i < ADDCMUL_INPUT_NUM; ++i) {
        const gert::Shape* inShape = context->GetInputShape(i);
        if (inShape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        gert::Shape nextShape;
        if (BroadcastShape(mergedShape, *inShape, nextShape) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        mergedShape = nextShape;
    }

    for (size_t i = 0; i < ADDCMUL_OUTPUT_NUM; ++i) {
        gert::Shape* outputShape = context->GetOutputShape(i);
        if (outputShape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *outputShape = mergedShape;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Addcmul).InferShape(InferShapeAddcmul);

} // namespace ops
