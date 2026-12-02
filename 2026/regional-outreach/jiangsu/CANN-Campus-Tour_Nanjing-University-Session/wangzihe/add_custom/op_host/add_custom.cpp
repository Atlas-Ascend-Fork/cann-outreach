/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 包含三部分内容：
 *   1. Tiling 实现（optiling::TilingFunc）
 *   2. Shape / 数据类型推导（ge::InferShape / ge::InferDataType）
 *   3. 算子原型注册（ops::AddCustom + OP_ADD）
 *
 * 算子功能：z = x + y（逐元素加法）
 *   - 输入 x、y：2维张量 [N2, N1]，float16，ND 格式
 *   - 输出 z  ：与输入 x 相同 shape
 */
#include <cstddef>

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 并行核数（Block 维数）
const uint32_t BLOCK_DIM = 8;
// 每个核上数据分块个数
const uint32_t TILE_NUM = 8;

// Tiling函数：根据输入shape计算TilingData，并写回Tiling上下文
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    // 获取输入x的总元素个数
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    // 设置Block维数（核数）
    context->SetBlockDim(BLOCK_DIM);
    // 设置Tiling字段
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    // 将TilingData序列化写入Tiling缓冲区
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    // 本算子不使用workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// Shape推导：输出z与输入x的shape相同
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x_shape = context->GetInputShape(0);
    gert::Shape *z_shape = context->GetOutputShape(0);
    *z_shape = *x_shape;
    return GRAPH_SUCCESS;
}

// 数据类型推导：输出z与输入x的数据类型相同
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
// add_custom 算子原型定义
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // add_custom算子的第一个输入
        this->Input("x")
            .ParamType(REQUIRED) // 代表输入必选
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // add_custom算子的第二个输入
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // add_custom算子的输出
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联InferShape、InferDataType函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 关联Tiling函数，并注册算子支持的AI处理器型号（请替换为实际支持的型号）
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
// 结束算子注册
OP_ADD(AddCustom);
} // namespace ops
