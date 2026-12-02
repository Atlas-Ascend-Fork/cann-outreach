#include "atanh_tiling.h"

#include "graph/types.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace ops {

// Host 侧 shape 推导：输出 shape 与输入 shape 完全一致
static ge::graphStatus InferShape4Atanh(gert::InferShapeContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputShape(0, *inputShape);
    return ge::GRAPH_SUCCESS;
}

// Host 侧数据类型推导：输入输出均为 float16
static ge::graphStatus InferDataType4Atanh(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

} // namespace ops

// atanh 算子定义：一个输入 x，一个输出 y，数据类型 float16，数据格式 ND
namespace ops {

class AtanhOp : public OpDef {
public:
    explicit AtanhOp(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->AICore().SetTiling(Tiling4Atanh);

        // 支持的 AI 处理器型号
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910");
        this->AICore().AddConfig("ascend310p");
    }
};

OP_ADD(AtanhOp);

} // namespace ops
