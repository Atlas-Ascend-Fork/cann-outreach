/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现：
 *        1. Tiling 实现（optiling::TilingFunc）
 *        2. 输出 Shape / DataType 推导（ge::InferShape / ge::InferDataType）
 *        3. 算子原型注册（ops::AddCustom）
 *
 * 算子规格：z = x + y（逐元素加法）
 *   输入 x、y：2D [N2, N1]，float16，ND
 *   输出 z：   2D [N2, N1]，float16，ND
 */
#include <cstddef>
#include "register/op_def_registry.h"
#include "add_custom_tiling.h"

namespace optiling {

// 参与计算的 AI Core 数量（numBlocks）
const uint32_t BLOCK_DIM = 8;

/**
 * @brief Tiling 函数：根据输入 shape 计算 Kernel 所需的 tiling 参数并序列化
 */
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    TilingData tiling;
    // 输入 x 的总元素数（2D [N2, N1] => N2 * N1）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    // 设置参与计算的核数
    context->SetBlockDim(BLOCK_DIM);

    // 每核平均元素数（向上取整），并对齐到 32B（16 个 half 元素），保证各核 DMA 起始地址对齐
    uint32_t coreLength = (totalLength + BLOCK_DIM - 1) / BLOCK_DIM;
    coreLength = (coreLength + ALIGN_ELEMS - 1) / ALIGN_ELEMS * ALIGN_ELEMS;

    // 每核总分块数（向上取整）
    uint32_t tileNum = (coreLength + TILE_LENGTH - 1) / TILE_LENGTH;

    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);
    // 将 TilingData 序列化为字节流
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 本算子不需要 workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {

/**
 * @brief Shape 推导：输出 z 的 shape 与输入 x 相同
 */
static graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* z_shape = context->GetOutputShape(0);
    *z_shape = *x_shape;
    return GRAPH_SUCCESS;
}

/**
 * @brief DataType 推导：输出 z 的数据类型与输入 x 相同
 */
static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {

/**
 * @brief 算子原型定义
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
        // add_custom 算子的第一个输入
        this->Input("x")
            .ParamType(REQUIRED)                    // 代表输入必选
            .DataType({ ge::DT_FLOAT16 })           // 输入支持的数据类型
            .Format({ ge::FORMAT_ND });             // 输入支持的数据格式
        // add_custom 算子的第二个输入
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT16 })
            .Format({ ge::FORMAT_ND });
        // add_custom 算子的输出
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT16 })
            .Format({ ge::FORMAT_ND });
        // 关联 Shape / DataType 推导函数（算子入图场景需要）
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        // 关联 Tiling 函数
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 注册算子支持的 AI 处理器型号，请替换为实际支持的 AI 处理器型号
        // （与 CMakePresets.json 中 ASCEND_COMPUTE_UNIT 的取值保持一致，如 Ascend910B / Ascend310P）
        this->AICore().AddConfig("ascendxxx");
    }
};

// 结束算子注册
OP_ADD(AddCustom);
} // namespace ops
