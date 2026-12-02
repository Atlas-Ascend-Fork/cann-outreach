// add_custom 算子 Host 侧实现
// 包含三部分：算子原型注册、shape/数据类型推导、Tiling 实现
// 算子功能: z = x + y（逐元素加法），fp16 / ND / 2维
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 固定Tiling参数，需与 Kernel 侧 BUFFER_NUM、STATIC_TILE_LENGTH 配套，
// 共同决定支持的数据规模:
//   total = NUM_BLOCKS * TILE_NUM * BUFFER_NUM * STATIC_TILE_LENGTH = 16384
const uint32_t NUM_BLOCKS = 8;
const uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 总计算数据量（取输入0的元素总数）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    // 设置参与计算的 AICore 数量
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 填写传递给 Kernel 的 Tiling 数据
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 本算子不使用 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// shape推导: 输出shape与输入x相同
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 数据类型推导: 输出dtype与输入x相同
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
// 算子原型注册
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b3");  // 构建目标，需与顶层 CMakeLists.txt 的 ASCEND_SOC_SERIES 保持一致
    }
};
OP_ADD(AddCustom);
} // namespace ops
