/*!
 * \file less_equal_infershape.cpp
 * \brief LessEqual 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

constexpr size_t LESSEQUAL_OUTPUT_NUM = 1;

// numpy 广播：右对齐逐维取最大值；同 shape 时结果即为原 shape。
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
            dim = -1;
        } else {
            return ge::GRAPH_FAILED;
        }
        result.SetDim(rank - 1 - i, dim);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    const gert::Shape* x1Shape = context->GetInputShape(0);
    const gert::Shape* x2Shape = context->GetInputShape(1);
    if (x1Shape == nullptr || x2Shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape mergedShape;
    if (BroadcastShape(*x1Shape, *x2Shape, mergedShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    for (size_t i = 0; i < LESSEQUAL_OUTPUT_NUM; ++i) {
        gert::Shape* outputShape = context->GetOutputShape(i);
        if (outputShape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *outputShape = mergedShape;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);

} // namespace ops
