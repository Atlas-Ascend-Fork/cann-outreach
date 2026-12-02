// atanh 算子 host 侧：shape 推理、数据类型推理、tiling 计算、算子注册
#include "atanh_tiling.h"
#include "register/op_def.h"
#include "tiling/platform/platform_util.h"

namespace optiling {

// tiling：解析输入 shape，计算分块并下发给核函数
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);

    // 4 维 [N4,N3,N2,N1] 拍平后的总元素数
    uint32_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }

    context->SetBlockDim(8);   // 使用 8 个 AI Core

    AtanhTilingData tiling;
    tiling.set_totalLength(totalLength);
    auto raw = context->GetRawTilingData();
    tiling.SaveToBuffer(raw->GetData(), raw->GetSize());
    context->SetRawTilingData(raw);
    return ge::GRAPH_SUCCESS;
}

}   // namespace optiling

namespace ops {

// shape 推理：输出 shape 与输入一致
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 数据类型推理：输出为 float16
static ge::graphStatus InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

}   // namespace ops

// 算子注册：1 输入 x，1 输出 y，float16，ND
namespace ops {
class Atanh : public OpDef {
public:
    explicit Atanh(std::string name = "Atanh") : OpDef(name)
    {
        this->Input("x")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");   // 按实际芯片型号调整
    }
};
OP_ADD(Atanh);

IMPL_OP(Atanh)
    .InferShape(optiling::InferShapeFunc)
    .InferDataType(optiling::InferDataTypeFunc);
}   // namespace ops
