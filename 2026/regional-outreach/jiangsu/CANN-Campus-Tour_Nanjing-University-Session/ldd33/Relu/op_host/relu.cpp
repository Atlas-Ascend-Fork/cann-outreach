/**
 * @file relu.cpp
 * @brief Relu算子Host侧实现（AscendC）
 *
 * 功能：y = max(0, x)，逐元素激活
 * 规格：输入x、输出y各1个；4维shape [N4,N3,N2,N1]；float16；ND格式
 *
 * 本文件包含三部分内容：
 *   1. namespace optiling —— Tiling函数：计算元素总量、配置核数、填充TilingData
 *   2. namespace ge       —— InferShape/InferDataType：输出shape与数据类型同输入
 *   3. namespace ops      —— 算子原型注册（1输入1输出，DT_FLOAT16，FORMAT_ND）
 */
#include <cstddef>
#include <cstdint>

#include "relu_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

// 启动的AICore核数（数据均分给8个核并行处理）
const uint32_t NUM_BLOCKS = 8;
// 每个核上的计算数据分块数
const uint32_t TILE_NUM = 8;
// 双缓冲个数（必须与Kernel侧实现的BUFFER_NUM一致）
const uint32_t BUFFER_NUM = 2;

// Relu算子Tiling函数
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 4维shape [N4,N3,N2,N1]，元素总数 = 各维之积
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 约束：元素总数必须能被 NUM_BLOCKS × TILE_NUM × BUFFER_NUM（= 8×8×2 = 128）整除，
    // 否则Kernel侧多核切分与双缓冲分块无法整除
    if (totalLength == 0 || totalLength % (NUM_BLOCKS * TILE_NUM * BUFFER_NUM) != 0) {
        return ge::GRAPH_FAILED;
    }

    // 配置启动核数
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 填充Tiling参数（通过tiling通道传递给Kernel侧）
    ReluTilingData *tiling = context->GetTilingData<ReluTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // Relu算子不需要workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

// Shape推导：输出shape与输入shape相同（保持4维 [N4,N3,N2,N1]）
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    // Relu要求输入为4维
    if (xShape->GetDimNum() != 4) {
        return GRAPH_FAILED;
    }
    gert::Shape *yShape = context->GetOutputShape(0);
    *yShape = *xShape;
    return GRAPH_SUCCESS;
}

// 数据类型推导：输出数据类型与输入数据类型相同（float16）
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

// Relu算子原型注册
class Relu : public OpDef {
public:
    explicit Relu(const char *name) : OpDef(name)
    {
        // 输入x：float16，ND格式
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输出y：float16，ND格式
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            // 构建目标，需与顶层CMakeLists.txt中ASCEND_SOC_SERIES保持一致
            .AddConfig("Ascend910B");
    }
};

OP_ADD(Relu);

}  // namespace ops
