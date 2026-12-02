/**
 * @file add_custom.cpp
 * @brief AscendC 自定义算子 add_custom 的 Host（主机端）实现。
 *
 * 包含三部分：
 *   1. namespace optiling —— Tiling 函数：根据输入 shape 计算切分参数，写入 TilingData。
 *   2. namespace ge       —— InferShape / InferDataType：输出 shape 与数据类型推导。
 *   3. namespace ops      —— 算子原型注册（OpDef）：声明输入输出、数据类型、格式，并绑定 Tiling。
 *
 * 算子规格：
 *   输入 x、y：float16（DT_FLOAT16），2D [N2, N1]，FORMAT_ND
 *   输出 z   ：float16，与输入 x 同 shape，FORMAT_ND
 *   数学公式：z = x + y（逐元素加法）
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t NUM_BLOCKS = 8;  // 参与计算的 AICore 数量
const uint32_t TILE_NUM = 8;    // 每个核上总计算数据分块个数

/**
 * Tiling 函数：根据输入 shape 计算切分参数并写入 TilingData，供 Kernel 侧使用。
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入 0（x）的总元素个数：2D 张量 [N2, N1] 即 N2 * N1
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 获取并填充 TilingData（标准 C++ 结构体，必须显式赋值）
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 本算子不需要额外 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// 输出 shape 推导：z 与输入 x 同 shape
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 输出数据类型推导：z 与输入 x 同类型（float16）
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
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输入 y：float16，ND 格式
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输出 z：float16，ND 格式
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // 绑定 shape / 数据类型推导
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // 绑定 AICore Tiling 与硬件配置（ascend910b 需按目标芯片修改，并与 CMake 的 SOC 系列保持一致）
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
} // namespace ops
