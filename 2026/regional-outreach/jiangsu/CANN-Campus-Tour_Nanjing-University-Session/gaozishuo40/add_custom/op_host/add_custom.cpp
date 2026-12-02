/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Host 侧实现
 *
 * 包含三部分内容：
 * 1. namespace optiling：Tiling 实现，根据输入 shape 计算数据切分参数；
 * 2. namespace ge：InferShape / InferDataType shape 与数据类型推导；
 * 3. namespace ops：算子原型注册（输入输出、AI 处理器型号配置）。
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 默认并行参数：BLOCK_DIM 个核并行，每个核内数据再切分为 TILE_NUM * BUFFER_NUM 块
const uint32_t BLOCK_DIM = 8;
const uint32_t TILE_NUM = 8;
const uint32_t BUFFER_NUM = 2;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入为二维 shape [N2, N1]，总数据量为 N2 * N1
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 根据总数据量选择核数，保证 totalLength 可被核内分块整除
    uint32_t blockDim = BLOCK_DIM;
    while (blockDim > 1 && totalLength % (blockDim * TILE_NUM * BUFFER_NUM) != 0) {
        blockDim /= 2;
    }
    context->SetBlockDim(blockDim);

    TilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 本算子无需 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// shape 推导：z 与 x 同 shape
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 数据类型推导：z 与 x 数据类型一致
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：float16，ND 格式
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 y：float16，ND 格式
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z：float16，ND 格式
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 shape 推导与数据类型推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 关联 Tiling 函数
        this->AICore().SetTiling(optiling::TilingFunc);
        // 注册算子支持的 AI 处理器型号，请替换为实际型号（如 ascend910b3）
        this->AICore().AddConfig("ascendxxx");
    }
};
// 算子原型注册
OP_ADD(AddCustom);
} // namespace ops
