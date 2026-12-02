#include "gcd123_tiling.h"

#include <algorithm>
#include <vector>

#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace optiling {

// 校验 self 与 other 满足 4 维 Broadcast 关系，并计算 broadcast 后的 Shape
static bool BroadcastShapes(const gert::Shape& self, const gert::Shape& other,
                            gert::Shape& out) {
    if (self.GetDimNum() != 4 || other.GetDimNum() != 4) {
        return false;
    }
    std::vector<int64_t> dims(4, 0);
    for (int64_t i = 0; i < 4; ++i) {
        int64_t d1 = self.GetDim(i);
        int64_t d2 = other.GetDim(i);
        if (d1 == d2 || d2 == 1) {
            dims[i] = d1;
        } else if (d1 == 1) {
            dims[i] = d2;
        } else {
            return false;
        }
    }
    out = gert::Shape(dims);
    return true;
}

// Shape 推导: 输出 Shape = self 与 other broadcast 之后的 Shape
static ge::graphStatus InferShape4Gcd123(gert::InferShapeContext* context) {
    const gert::Shape* selfShape = context->GetInputShape(0);
    const gert::Shape* otherShape = context->GetInputShape(1);
    if (selfShape == nullptr || otherShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape outShape;
    if (!BroadcastShapes(*selfShape, *otherShape, outShape)) {
        // 不满足 broadcast 关系
        return ge::GRAPH_FAILED;
    }
    gert::Shape* out = context->GetOutputShape(0);
    if (out == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *out = outShape;
    return ge::GRAPH_SUCCESS;
}

// 数据类型推导: 输入输出均为 float16
static ge::graphStatus InferDtype4Gcd123(gert::InferDataTypeContext* context) {
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4Gcd123(gert::TilingContext* context) {
    const gert::Shape* selfShape = context->GetInputShape(0);
    const gert::Shape* otherShape = context->GetInputShape(1);
    if (selfShape == nullptr || otherShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape outShape;
    if (!BroadcastShapes(*selfShape, *otherShape, outShape)) {
        return ge::GRAPH_FAILED;
    }

    uint64_t totalElements = 1;
    for (int64_t i = 0; i < 4; ++i) {
        totalElements *= static_cast<uint64_t>(outShape.GetDim(i));
    }

    // 每核处理的 tile 长度（元素数）
    const uint32_t tileLength = 8192;
    uint32_t blockDim = static_cast<uint32_t>((totalElements + tileLength - 1) / tileLength);
    if (blockDim == 0) {
        blockDim = 1;
    }

    Gcd123TilingData tiling;
    tiling.set_totalElements(static_cast<uint32_t>(totalElements));
    tiling.set_selfShape0(static_cast<uint32_t>(selfShape->GetDim(0)));
    tiling.set_selfShape1(static_cast<uint32_t>(selfShape->GetDim(1)));
    tiling.set_selfShape2(static_cast<uint32_t>(selfShape->GetDim(2)));
    tiling.set_selfShape3(static_cast<uint32_t>(selfShape->GetDim(3)));
    tiling.set_otherShape0(static_cast<uint32_t>(otherShape->GetDim(0)));
    tiling.set_otherShape1(static_cast<uint32_t>(otherShape->GetDim(1)));
    tiling.set_otherShape2(static_cast<uint32_t>(otherShape->GetDim(2)));
    tiling.set_otherShape3(static_cast<uint32_t>(otherShape->GetDim(3)));
    tiling.set_outShape0(static_cast<uint32_t>(outShape.GetDim(0)));
    tiling.set_outShape1(static_cast<uint32_t>(outShape.GetDim(1)));
    tiling.set_outShape2(static_cast<uint32_t>(outShape.GetDim(2)));
    tiling.set_outShape3(static_cast<uint32_t>(outShape.GetDim(3)));
    tiling.set_tileLength(tileLength);

    context->SetBlockDim(blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->SetTilingKey(1);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

IMPL_OP(Gcd123)
    .InferShape(optiling::InferShape4Gcd123)
    .InferDataType(optiling::InferDtype4Gcd123)
    .Tiling(optiling::Tiling4Gcd123);

} // namespace ops
