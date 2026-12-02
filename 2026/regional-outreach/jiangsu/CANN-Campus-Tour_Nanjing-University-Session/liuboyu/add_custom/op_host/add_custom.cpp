/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现，包含三部分：
 *   1. namespace optiling —— TilingFunc：读取输入 shape，计算并写入 TilingData 与核数；
 *   2. namespace ge       —— InferShape / InferDataType：图模式下的输出 shape / dtype 推导；
 *   3. namespace ops      —— class AddCustom : public OpDef：算子原型定义与算子注册。
 *
 * 算子语义：z = x + y；数据类型 float16；数据格式 ND；shape 2 维 [N2, N1]。
 */
#include <cstddef>
#include <cstdint>

#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 核数：数据并行的 block 数量（整体数据按此数量切分到多个 AICore）
const uint32_t NUM_BLOCKS = 8;
// 单核数据切分的块数（核内流水分块数量），需与核函数侧 BUFFER_NUM / STATIC_TILE_LENGTH 配套
const uint32_t TILE_NUM = 8;

// Host 侧 Tiling 函数：框架在核函数启动前调用，写入核函数运行所需参数
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 获取 TilingData 结构体指针（标准 C++ 结构体方式）
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();

    // 读取第一个输入 x 的总元素数（2 维 shape [N2, N1] => N2 * N1）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 设置 SIMD 核数（对应核函数侧 GetBlockNum()）
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 写入核函数侧将要读取的全部字段
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 本算子不需要额外 workspace（未使用需要系统 workspace 的高阶 API）
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 输出 shape 推导：逐元素加法不改变形状，z 的 shape 与输入 x 一致
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 输出 dtype 推导：z 的数据类型与输入 x 一致
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
// 算子原型定义：声明输入 x / y、输出 z（均为 float16 / ND），
// 关联 Tiling 与推导函数，并声明支持的 AI 处理器型号
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：float16，ND
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输入 y：float16，ND
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输出 z：float16，ND
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        // 注册图模式下的输出 shape / dtype 推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // 关联 Host 侧 Tiling 函数，并声明支持的 AI 处理器型号
        // 注意：AddConfig 的取值必须与 CMake 中 ASCEND_SOC_SERIES 保持一致
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b3");
    }
};

// 结束算子注册
OP_ADD(AddCustom);
}  // namespace ops
