#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace ops {

// Host 侧 Tiling 函数：根据输入形状计算 tiling 数据
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    optiling::TilingData tiling;

    // x、y、z 同 shape，取 x 的元素总数（2 维 [N2, N1]，ND 格式）
    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = static_cast<uint32_t>(xShape->GetStorageShape().GetShapeSize());

    // 单核处理，totalLength 分为 tileNum 块（要求 totalLength 可被 tileNum 整除，
    // 常见测试形状 [8, 2048]、[16, 128] 均满足）
    context->SetBlockDim(1);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(8);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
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
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore().SetTiling(TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910");
        this->AICore().AddConfig("ascend310p");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
