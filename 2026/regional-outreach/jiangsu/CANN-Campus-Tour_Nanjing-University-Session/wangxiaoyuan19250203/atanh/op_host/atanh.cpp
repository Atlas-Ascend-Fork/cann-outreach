#include "atanh_tiling.h"

#include <vector>

#include "register/op_registry.h"
#include "kernel_tiling/kernel_tiling.h"
#include "graph/utils/type_utils.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace ops {

class Atanh : public UserOpRegisterBase {
public:
    Atanh() : UserOpRegisterBase("Atanh") {}
};

static graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape; // 4 维 [N4, N3, N2, N1]，输出与输入同形
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

} // namespace ops

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 单核处理， tile 大小按 8 半字对齐
    context->SetBlockDim(1);

    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = 1;
    for (int64_t i = 0; i < xShape->GetStorageShape().GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(xShape->GetStorageShape().GetDim(i));
    }

    AtanhTilingData tiling;
    tiling.totalLength = totalLength;
    // 每次处理不超过 8192 个元素，向上对齐到 8
    uint32_t tileLength = totalLength > 8192 ? 8192 : totalLength;
    tileLength = (tileLength + 7) / 8 * 8;
    tiling.tileLength = tileLength;
    tiling.blockNum = 1;

    gert::TilingData *tilingData = context->GetRawTilingData();
    if (tilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (tilingData->AppendData(&tiling, sizeof(tiling)) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

REGISTER_OP(Atanh)
    .Input("x")
    .Output("y")
    .Attr("dtype")
    .InputDataType(0, ge::DT_FLOAT16)
    .OutputDataType(0, ge::DT_FLOAT16)
    .SetInferShape(InferShapeFunc)
    .SetInferDataType(InferDataTypeFunc);

REGISTER_TILING("Atanh", optiling::TilingFunc);

} // namespace ops
