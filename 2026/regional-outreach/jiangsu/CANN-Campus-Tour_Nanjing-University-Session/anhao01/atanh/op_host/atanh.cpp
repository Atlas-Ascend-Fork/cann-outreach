#include "atanh_tiling.h"

#include <vector>

#include "graph/op_tiling.h"
#include "graph/operator_reg.h"
#include "kernel_tiling/kernel_tiling.h"
#include "register/op_registry.h"

using namespace ge;
using namespace AscendC;

namespace ge {

// shape 推导：输出 shape 与输入一致（[N4, N3, N2, N1]）
static graph::Status InferShape(IRInferShapeContext *context)
{
    const graph::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return graph::GRAPH_FAILED;
    }
    graph::Shape yShape(*xShape);
    context->SetOutputShape(0, yShape);
    return graph::GRAPH_SUCCESS;
}

// 数据类型推导：输出与输入一致（float16）
static graph::Status InferDataType(IRInferDataTypeContext *context)
{
    context->SetOutputDtype(0, context->GetInputDtype(0));
    return graph::GRAPH_SUCCESS;
}

} // namespace ge

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t totalLength = 1;
    const gert::Shape &shape = xShape->GetStorageShape();
    for (int32_t i = 0; i < shape.GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(shape.GetDim(i));
    }

    // 单次处理长度：不超过 8192，向上对齐到 8 的倍数
    uint32_t tileLength = totalLength > 8192 ? 8192 : totalLength;
    tileLength = (tileLength + 7) / 8 * 8;

    AtanhTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(tileLength);

    context->SetBlockDim(1);
    tiling.SaveToBuffer(context->GetRawTilingDataPointer(), context->GetRawTilingDataSizeInBytes());
    context->RawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

IMPL_OP(Atanh)
    .InferShape(InferShape)
    .InferDataType(InferDataType);

} // namespace ge

namespace optiling {

REGISTER_TILING_KERNEL(Atanh, TilingFunc);

} // namespace optiling
