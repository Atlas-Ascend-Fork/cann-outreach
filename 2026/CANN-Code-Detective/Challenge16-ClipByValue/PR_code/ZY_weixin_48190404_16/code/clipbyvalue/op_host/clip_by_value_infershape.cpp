/*!
 * \file clip_by_value_infershape.cpp
 * \brief ClipByValue 算子形状推导（草稿）
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

constexpr size_t CLIPBYVALUE_OUTPUT_NUM = 1;

// numpy 广播：右对齐逐维取最大值；三路同 shape 时结果即为原 shape。
static ge::graphStatus BroadcastShape(const gert::Shape& a, const gert::Shape& b, gert::Shape& result)
{
    const size_t dimA = a.GetDimNum();
    const size_t dimB = b.GetDimNum();
    const size_t rank = (dimA > dimB) ? dimA : dimB;
    result.SetDimNum(rank);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t va = (i < dimA) ? a.GetDim(dimA - 1 - i) : 1;
        const int64_t vb = (i < dimB) ? b.GetDim(dimB - 1 - i) : 1;
        int64_t v = 1;
        if (va == vb) {
            v = va;
        } else if (va == 1) {
            v = vb;
        } else if (vb == 1) {
            v = va;
        } else if (va < 0 || vb < 0) {
            v = -1;
        } else {
            return ge::GRAPH_FAILED;
        }
        result.SetDim(rank - 1 - i, v);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeClipByValue(gert::InferShapeContext* context)
{
    gert::Shape merged;
    for (size_t i = 0; i < 3; ++i) {
        const gert::Shape* in = context->GetInputShape(i);
        if (in == nullptr) {
            return ge::GRAPH_FAILED;
        }
        if (i == 0) {
            merged = *in;
        } else {
            gert::Shape next;
            if (BroadcastShape(merged, *in, next) != ge::GRAPH_SUCCESS) {
                return ge::GRAPH_FAILED;
            }
            merged = next;
        }
    }

    for (size_t i = 0; i < CLIPBYVALUE_OUTPUT_NUM; ++i) {
        gert::Shape* out = context->GetOutputShape(i);
        if (out == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *out = merged;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClipByValue).InferShape(InferShapeClipByValue);

} // namespace ops
