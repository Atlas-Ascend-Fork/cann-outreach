#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include <algorithm>
#include <limits>
#include <vector>
#include "../op_kernel/less_equal_tiling_data.h"
namespace LessEqualHost {
// Shape inference accepts -1 as an unknown dimension.
inline bool BroadcastShape(const std::vector<int64_t>& a, const std::vector<int64_t>& b,
                           std::vector<int64_t>& result)
{
    const size_t rank = std::max(a.size(), b.size());
    if (rank > LESSEQUAL_MAX_RANK) return false;
    result.assign(rank, 1);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t x = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
        const int64_t y = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
        if (x < -1 || y < -1) return false;
        if (x == y) result[i] = x;
        else if (x == 1) result[i] = y;
        else if (y == 1) result[i] = x;
        else if (x == -1) result[i] = y;
        else if (y == -1) result[i] = x;
        else return false;
    }
    return true;
}
}
namespace ops {
static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* a = context->GetInputShape(0);
    const auto* b = context->GetInputShape(1);
    auto* output = context->GetOutputShape(0);
    if (a == nullptr || b == nullptr || output == nullptr) return ge::GRAPH_FAILED;
    if ((a->GetDimNum() == 1 && a->GetDim(0) == -2) ||
        (b->GetDimNum() == 1 && b->GetDim(0) == -2)) {
        output->SetDimNum(1);
        output->SetDim(0, -2);
        return ge::GRAPH_SUCCESS;
    }
    std::vector<int64_t> ad, bd, result;
    for (size_t i = 0; i < a->GetDimNum(); ++i) ad.push_back(a->GetDim(i));
    for (size_t i = 0; i < b->GetDimNum(); ++i) bd.push_back(b->GetDim(i));
    if (!LessEqualHost::BroadcastShape(ad, bd, result)) return ge::GRAPH_FAILED;
    output->SetDimNum(result.size());
    for (size_t i = 0; i < result.size(); ++i) output->SetDim(i, result[i]);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDataTypeLessEqual(gert::InferDataTypeContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    context->SetOutputDataType(0, ge::DT_BOOL);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual).InferDataType(InferDataTypeLessEqual);
}
