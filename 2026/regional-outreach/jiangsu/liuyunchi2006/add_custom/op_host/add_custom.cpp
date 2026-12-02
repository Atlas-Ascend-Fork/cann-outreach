#include "register/op_def_registry.h"
#include "add_custom_tiling.h"
#include <vector>

using namespace ge;

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x、y：2 维 [N2, N1]，float16，ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 输出 z
        this->Output("z")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::AddCustomTiling)
            .SetTilingKey(optiling::AddCustomTilingKey);

        OpDefFactory::Instance().RegisterOpDef(this);
    }

    // 根据输入推导输出形状：z 与 x 同形（要求 x、y 形状一致）
    static graph::Status InferShape(int32_t index, const size_t numInputs,
                                    const std::vector<const gert::Shape *> &inShapes,
                                    gert::Shape *outShapes)
    {
        *outShapes = *inShapes[0];
        return graph::GRAPH_SUCCESS;
    }
};

namespace optiling {
// 生成 tiling：总长度 = 各维乘积
static uint32_t AddCustomTiling(const gert::TilingContext *context)
{
    auto xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }

    AddCustomTilingData tiling;
    tiling.totalLength = totalLength;
    tiling.tileNum = totalLength / 4096;

    context->GetRawTilingData()->SetDataSize(sizeof(tiling));
    *reinterpret_cast<AddCustomTilingData *>(context->GetRawTilingData()->GetData()) = tiling;
    return 0;
}

static uint32_t AddCustomTilingKey(const gert::TilingContext *context)
{
    return 0; // 单一实现，固定 tiling key
}
} // namespace optiling

OP_DEF(addcustom, ops::AddCustom, "add_custom");

} // namespace ops
