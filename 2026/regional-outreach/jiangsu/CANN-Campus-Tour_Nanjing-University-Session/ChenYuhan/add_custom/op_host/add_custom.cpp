#include <vector>

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "log/log.h"

using namespace ge;

namespace optiling {
constexpr uint32_t TILE_NUM = 8;  // 每个core内部循环次数

static ge::graphStatus AddCustomTilingFunc(g::Node &node, TilingInfo *tilingInfo)
{
    if (tilingInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 输入shape为2维[N1, N2]，元素总数 = 各维乘积
    g::GeTensorDesc desc = node.GetInputDesc(0);
    uint64_t totalLength = desc.GetShape().GetShapeSize();
    if (totalLength == 0) {
        LOGD("AddCustom input shape size is 0");
        return ge::GRAPH_FAILED;
    }

    tilingInfo->SetBlockDim(USE_CORE_NUM);

    AddCustomTilingData tilingData;
    tilingData.totalLength = static_cast<uint32_t>(totalLength);
    tilingData.blockLength = static_cast<uint32_t>(totalLength) / USE_CORE_NUM;
    tilingData.tileNum = TILE_NUM;
    tilingInfo->SetTilingData(tilingData);

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus AddCustomInferShapeFunc(g::InferenceContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    // z.shape = x.shape（逐元素加法，两个输入shape需一致）
    g::Shape xShape = context->GetInputShape(0);
    g::Shape yShape = context->GetInputShape(1);
    if (xShape.GetShapeNum() != 2 || yShape.GetShapeNum() != 2) {
        return GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape.GetShapeNum(); i++) {
        if (xShape.GetDim(i) != yShape.GetDim(i)) {
            return GRAPH_FAILED;
        }
    }
    context->SetOutputShape(0, xShape);
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Attr("kernel_name").AttrType(OPTIONAL).String("add_custom");
    }
};

OP_ADD(AddCustom);
}  // namespace ops

IMPL_OP(AddCustom)
    .Tiling(optiling::AddCustomTilingFunc)
    .InferShape(ge::AddCustomInferShapeFunc);
