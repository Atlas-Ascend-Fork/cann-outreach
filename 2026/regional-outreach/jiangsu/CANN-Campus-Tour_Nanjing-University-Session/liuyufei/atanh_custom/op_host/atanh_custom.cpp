#include "register/op_def_registry.h"

#include "atanh_custom_tiling.h"

namespace optiling {

constexpr uint32_t BLOCK_DIM = 8;  // 使用的 AI Core 数量，可按实际型号调整

// Tiling：计算总数据量并按核数均分，写入 TilingData 传递给 kernel
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    uint32_t totalLength = static_cast<uint32_t>(
        context->GetInputShape(0)->GetOriginShape().GetShapeSize());
    context->SetBlockDim(BLOCK_DIM);

    TilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_perCoreNum((totalLength + BLOCK_DIM - 1) / BLOCK_DIM);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(1);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

// Shape 推导：输出与输入同 shape，要求 4 维 [N4, N3, N2, N1]
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;  // 约束：仅支持 4 维输入
    }
    gert::Shape *yShape = context->GetOutputShape(0);
    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 数据类型推导：输出固定 float16
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class AtanhCustom : public OpDef {
public:
    explicit AtanhCustom(const char *name) : OpDef(name)
    {
        // 输入 x：float16，ND 格式
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 输出 y：float16，ND 格式
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");  // 请替换为实际 AI 处理器型号，如 ascend310b
    }
};

OP_ADD(AtanhCustom);

}  // namespace ops
