/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Host 侧实现
 *
 * AddCustom 算子对两个输入张量 x、y 执行逐元素加法，得到输出张量 z，即：
 *
 *     z = x + y
 *
 * 约束：
 *   - x、y、z 的数据类型为 float16 (fp16)
 *   - 数据格式为 ND
 *   - shape 为 2 维，如 [N2, N1]
 *
 * 本文件包含三部分：
 *   1. Tiling 计算（optiling::TilingFunc）：根据输入 shape 计算切分参数并序列化
 *   2. Shape / 数据类型推导（ge::InferShape / ge::InferDataType）：入图场景使用
 *   3. 算子原型注册（ops::AddCustom）：算子注册入口
 */

#include <cstdint>
#include <cstddef>

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"

#include "add_custom_tiling.h"

// ===========================================================================
// 1. Tiling 实现
// ===========================================================================
namespace optiling {

// 参与并行计算的 AI Core 数量。
// 请根据目标昇腾 AI 处理器的实际核数调整（可取芯片核数的整数倍以内），
// 并与 Kernel 侧 GetBlockNum() 的取值保持一致。
const uint32_t BLOCK_DIM = 8;

// 每个 AI Core 上数据的分块个数。
// 说明：Kernel 侧按 tileNum * BUFFER_NUM 个分块、每块
//       blockLength / tileNum / BUFFER_NUM 个元素处理，因此要求
//       totalLength 能被 (BLOCK_DIM * TILE_NUM * BUFFER_NUM) 整除，
//       以保证不遗漏末尾元素。测试用例采用的 shape 满足该约束。
const uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;

    // AddCustom 为逐元素算子：将 2 维 shape [N2, N1] 展平为总元素个数 N2 * N1
    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();

    // 设置并行 AI Core 数量
    context->SetBlockDim(BLOCK_DIM);

    // 填充 TilingData 字段
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);

    // 将 TilingData 序列化到 Tiling 缓冲区，传递给 Kernel 侧
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 设置 TilingKey，用于 Kernel 侧选择实现分支（本算子仅有一条实现，取 1）
    context->SetTilingKey(1);

    // AddCustom 不需要额外 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

// ===========================================================================
// 2. Shape / 数据类型推导（入图场景使用）
// ===========================================================================
namespace ge {

// AddCustom 的输出 shape 与输入 shape 完全相同
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// AddCustom 的输出数据类型与输入数据类型完全相同
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const gert::DataType inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}

} // namespace ge

// ===========================================================================
// 3. 算子原型注册（算子注册入口）
// ===========================================================================
namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：必选，float16，ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // 输入 y：必选，float16，ND
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // 输出 z：必选，float16，ND
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // 关联 Shape / 数据类型推导函数
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        // 关联 Tiling 函数，并注册算子支持的昇腾 AI 处理器型号。
        // 请将 "Ascend910B" 替换为实际支持的 AI 处理器型号，
        // 且需与 CMake 中的 ASCEND_SOC_SERIES 变量保持一致。
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("Ascend910B");
    }
};

// 结束算子注册
OP_ADD(AddCustom);

} // namespace ops
