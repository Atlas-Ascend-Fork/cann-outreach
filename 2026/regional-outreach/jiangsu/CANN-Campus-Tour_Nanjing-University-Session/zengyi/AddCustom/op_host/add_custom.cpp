/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 包含：算子原型注册（OpDef）、shape 推导（InferShape）、
 *       数据类型推导（InferDataType）、Tiling 实现（TilingFunc）
 *
 * 功能：z = x + y，输入 x、y 为 float16、ND（2 维，如 [N2, N1]）格式
 */

#include <vector>

#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"

#include "add_custom_tiling.h"

namespace ge {
/**
 * @brief 输出 shape 推导：输出 z 的 shape 与输入 x 一致
 */
ge::graphStatus InferShape(const std::vector<ge::GraphTensor> &inputTensors,
    std::vector<ge::GraphTensor> &outputTensors, ge::AclAttr *customAttrs)
{
    GE_CHECK_SUPPORT_INPUT_NUM(2);
    GE_CHECK_SUPPORT_OUTPUT_NUM(1);

    const ge::GraphTensor *input0 = inputTensors[0];
    ge::GraphTensor *output0 = outputTensors[0];
    ge::ShapeVectorTensorPtr input0Shape = input0->GetShape();
    if (input0Shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto output0Shape = output0->GetShape();
    if (output0Shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 输出 shape 等于输入 x 的 shape
    output0Shape->SetDimVec(input0Shape->GetDimVec());
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 输出数据类型推导：输出 z 的 dtype 与输入 x 一致
 */
ge::graphStatus InferDataType(const std::vector<ge::GraphTensor> &inputTensors,
    std::vector<ge::GraphTensor> &outputTensors, ge::AclAttr *customAttrs)
{
    GE_CHECK_SUPPORT_INPUT_NUM(2);
    GE_CHECK_SUPPORT_OUTPUT_NUM(1);

    auto output0 = outputTensors[0];
    auto output0DataType = output0.GetDataType();
    if (output0DataType != inputTensors[0].GetDataType()) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace optiling {
// 使用 8 个 AI Core 并行
const uint32_t BLOCK_DIM = 8;
// 每个核上数据分块个数
const uint32_t TILE_NUM = 8;

/**
 * @brief Host 侧 Tiling 函数：计算核函数启动和分块参数并写入 TilingData
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    // 总计算数据量 = 输入张量 x 的元素总数（如 2 维 [N2, N1] 即 N2 * N1）
    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();
    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    // 将 TilingData 序列化保存到 buffer 中
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(1);
    // 设置工作空间大小
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
/**
 * @brief add_custom 算子原型定义
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x
        this->Input("x")
            .ParamType(REQUIRED)                                    // 输入必选
            .DataType({ge::DT_FLOAT16})                             // 数据类型：float16
            .Format({ge::FORMAT_ND})                                // 数据格式：ND
            .UnknownShapeFormat({ge::FORMAT_ND});                   // 未知 Shape 情况下的 Format 默认值
        // 输入 y
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 输出 z
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 关联 shape 推导函数
        this->SetInferShape(ge::InferShape);
        // 关联数据类型推导函数
        this->SetInferDataType(ge::InferDataType);
        // 关联 Tiling 函数
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 注册算子支持的 AI 处理器型号，请替换为实际支持的型号
        // 例如：ascend310b1、ascend910b1 等（通过 npu-smi info 查询）
        this->AICore().AddConfig("ascend310b1");
    }
};
// 结束算子注册
OP_ADD(AddCustom);
} // namespace ops
