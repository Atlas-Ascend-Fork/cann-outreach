/**
 * @file add_custom.cpp
 * @brief add_custom 算子 host 侧实现：算子原型注册、shape 推导与 tiling 切分
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_util.h"

using namespace ge;

namespace optiling {
constexpr uint32_t TILE_LENGTH = 4096; // 与 kernel 侧保持一致

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);
    // 2 维张量 [N2, N1]，拉平后的元素总数
    uint32_t totalLength = xShape->GetStorageShape().GetShapeSize();

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;

    context->SetBlockDim(1); // 单核处理；可根据数据规模调整

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape; // z = x + y，z 与 x 同形状
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustomOp : public OpDef {
public:
    explicit AddCustomOp(const std::string &name) : OpDef(name)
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
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("coreType").AttrType(OPTIONAL).Int(0);

        this->SetInferShape(ge::InferShapeFunc)
            .SetInferDataType(ge::InferDataTypeFunc);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);
} // namespace ops
