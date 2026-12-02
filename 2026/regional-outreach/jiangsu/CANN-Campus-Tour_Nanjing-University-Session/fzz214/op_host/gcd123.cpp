#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"
#include "gcd123_tiling.h"

namespace {
constexpr size_t kRank = 4; // gcd123 固定 4 维 shape

// 右对齐取输入在第 i 维上的维度值；不足 4 维时补 1
int64_t DimAt(const gert::Shape* shape, size_t i, size_t rank)
{
    size_t dimNum = shape->GetDimNum();
    size_t offset = rank > dimNum ? rank - dimNum : 0;
    return i < offset ? 1 : shape->GetDim(i - offset);
}

// InferShape：输出 shape = self 与 other 按 4 维广播后的 shape
ge::graphStatus Gcd123InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* selfShape = context->GetInputShape(0);
    const gert::Shape* otherShape = context->GetInputShape(1);
    gert::Shape* outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape broadcastShape;
    for (size_t i = 0; i < kRank; ++i) {
        int64_t dSelf = DimAt(selfShape, i, kRank);
        int64_t dOther = DimAt(otherShape, i, kRank);
        if (dSelf != dOther && dSelf != 1 && dOther != 1) {
            // 不满足广播关系
            return ge::GRAPH_FAILED;
        }
        broadcastShape.AppendDim(std::max(dSelf, dOther));
    }
    *outShape = broadcastShape;
    return ge::GRAPH_SUCCESS;
}

// 计算输入在 4 维广播下的元素步长：广播维度步长为 0
void ComputeBroadcastStride(const gert::Shape* shape, size_t rank, uint64_t* stride)
{
    size_t dimNum = shape->GetDimNum();
    size_t offset = rank > dimNum ? rank - dimNum : 0;
    uint64_t inner = 1;
    for (int i = static_cast<int>(rank) - 1; i >= 0; --i) {
        int64_t d = i < static_cast<int>(offset) ? 1 : shape->GetDim(i - offset);
        stride[i] = d > 1 ? inner : 0;
        inner *= static_cast<uint64_t>(std::max<int64_t>(d, 1));
    }
}

// Tiling：拆分输出元素到多核，填入广播 shape 与两输入的广播步长
ge::graphStatus Gcd123TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* selfShape = context->GetInputShape(0);
    const gert::Shape* otherShape = context->GetInputShape(1);
    const gert::Shape* outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (outShape->GetDimNum() != kRank) {
        return ge::GRAPH_FAILED;
    }

    uint64_t totalNum = 1;
    for (size_t i = 0; i < kRank; ++i) {
        totalNum *= static_cast<uint64_t>(std::max<int64_t>(outShape->GetDim(i), 1));
    }

    uint64_t selfStride[kRank] = {0};
    uint64_t otherStride[kRank] = {0};
    ComputeBroadcastStride(selfShape, kRank, selfStride);
    ComputeBroadcastStride(otherShape, kRank, otherStride);

    optiling::TilingDataForGcd123 tiling;
    tiling.set_totalNum(totalNum);
    tiling.set_outDim0(static_cast<uint64_t>(outShape->GetDim(0)));
    tiling.set_outDim1(static_cast<uint64_t>(outShape->GetDim(1)));
    tiling.set_outDim2(static_cast<uint64_t>(outShape->GetDim(2)));
    tiling.set_outDim3(static_cast<uint64_t>(outShape->GetDim(3)));
    tiling.set_selfStride0(selfStride[0]);
    tiling.set_selfStride1(selfStride[1]);
    tiling.set_selfStride2(selfStride[2]);
    tiling.set_selfStride3(selfStride[3]);
    tiling.set_otherStride0(otherStride[0]);
    tiling.set_otherStride1(otherStride[1]);
    tiling.set_otherStride2(otherStride[2]);
    tiling.set_otherStride3(otherStride[3]);
    context->SetTilingData(tiling);

    context->SetBlockDim(static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(totalNum, 1), 8)));
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
IMPL_OP(Gcd123)
    .Input("self")
    .Input("other")
    .Output("out")
    .InferShape(Gcd123InferShape)
    .Tiling(Gcd123TilingFunc);
}
