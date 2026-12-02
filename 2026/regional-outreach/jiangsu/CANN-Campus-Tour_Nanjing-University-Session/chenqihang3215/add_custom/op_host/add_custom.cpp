#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace ge {
static graph::Status ShapeInference(graph::InferenceContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    OPS_CHECK(xShape == nullptr || yShape == nullptr || zShape == nullptr,
              VECTOR_INFER_SHAPE_INNER_ERR_REPORT("AddCustom", "Input or output shape is null."),
              return graph::GRAPH_FAILED);

    // 2维输入：[N2, N1]，x与y形状必须一致，z与x形状相同
    if (xShape->GetDimNum() != yShape->GetDimNum()) {
        return graph::GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape->GetDimNum(); i++) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return graph::GRAPH_FAILED;
        }
    }
    *zShape = *xShape;
    return graph::GRAPH_SUCCESS;
}
}  // namespace ge

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 本算子输入shape固定为2维：[N2, N1]
    const gert::Shape &xShape = context->GetInputShape(0)->GetStorageShape();
    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < xShape.GetDimNum(); i++) {
        totalLength *= xShape.GetDim(i);
    }

    // 计算可用AI Core核数
    auto platformInfo = context->GetPlatformInfo();
    uint32_t coreNum = static_cast<uint32_t>(platformInfo->get_core_num_Aicore());

    AddCustomTilingData tiling;
    tiling.totalLength = totalLength;
    tiling.tileNum = 8;  // 每个Core内部再分8片处理

    // 核间分配：数据量不足时按比例减少使用的核数
    uint32_t blockDim = coreNum;
    if (totalLength < coreNum * tiling.tileNum) {
        blockDim = (totalLength + tiling.tileNum - 1) / tiling.tileNum;
    }
    if (blockDim == 0) {
        blockDim = 1;
    }
    context->SetBlockDim(blockDim);

    // 写入tiling数据
    context->GetRawTilingData()->SetDataSize(sizeof(AddCustomTilingData));
    *reinterpret_cast<AddCustomTilingData *>(context->GetRawTilingData()->GetData()) = tiling;

    // 最小workspace（16B对齐）
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    workspaceSizes[0] = 16;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({{ge::DT_FLOAT16}})
            .Format({{ge::FORMAT_ND}});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({{ge::DT_FLOAT16}})
            .Format({{ge::FORMAT_ND}});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({{ge::DT_FLOAT16}})
            .Format({{ge::FORMAT_ND}});

        this->SetInferShape(ge::ShapeInference).SetInferDataType(nullptr);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b")
            .AddConfig("ascend310p");
    }
};

OP_ADD(AddCustom);
}  // namespace ops
