/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 职责：
 *  - InferShape:     z 的形状等于 x 的形状（并校验 x/y 形状一致）
 *  - InferDataType:  z 的数据类型等于 x（float16）
 *  - InferFormat:    z 的数据格式等于 x（ND）
 *  - 将上述推理函数与 Tiling 入口注册到 CANN 框架
 */
#include "add_custom_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform.h"
#include "tiling/tiling_base.h"
#include "utils/log_util.h"

namespace ge {

constexpr char OP_NAME[] = "AddCustom";
constexpr uint32_t INPUT_NUM = 2;
constexpr uint32_t OUTPUT_NUM = 1;

// 形状推理：z.shape == x.shape（x/y 形状必须一致）
ge::graphStatus AddCustomInferShape(const SingleInputList &inputs,
                                    SingleOutputList &outputs)
{
    if (inputs.size() != INPUT_NUM || outputs.size() != OUTPUT_NUM) {
        GE_LOG(UTILS, WARN, "add_custom input/output count invalid: in=%u out=%u",
               inputs.size(), outputs.size());
        return ge::graphStatus::GRAPH_FAILED;
    }
    const auto &xShape = inputs[0]->GetTensorDesc()->GetShape();
    const auto &yShape = inputs[1]->GetTensorDesc()->GetShape();
    if (xShape != yShape) {
        GE_LOG(UTILS, WARN, "add_custom requires x and y to have the same shape");
        return ge::graphStatus::GRAPH_FAILED;
    }
    outputs[0]->GetTensorDesc()->SetShape(xShape);
    return ge::graphStatus::GRAPH_SUCCESS;
}

// 数据类型推理：z.dtype == x.dtype（float16）
ge::graphStatus AddCustomInferDataType(const SingleInputList &inputs,
                                       SingleOutputList &outputs)
{
    if (inputs.size() != INPUT_NUM || outputs.size() != OUTPUT_NUM) {
        return ge::graphStatus::GRAPH_FAILED;
    }
    outputs[0]->GetTensorDesc()->SetDataType(
        inputs[0]->GetTensorDesc()->GetDataType());
    return ge::graphStatus::GRAPH_SUCCESS;
}

// 数据格式推理：z.format == x.format（ND）
ge::graphStatus AddCustomInferFormat(const SingleInputList &inputs,
                                     SingleOutputList &outputs)
{
    if (inputs.size() != INPUT_NUM || outputs.size() != OUTPUT_NUM) {
        return ge::graphStatus::GRAPH_FAILED;
    }
    outputs[0]->GetTensorDesc()->SetFormat(
        inputs[0]->GetTensorDesc()->GetFormat());
    return ge::graphStatus::GRAPH_SUCCESS;
}

// =============================================================================
// 算子注册
//
// 将形状/类型/格式推理函数与 Tiling 计算入口注册到 CANN 框架。
// 注册宏接口以目标 CANN 版本 register/op_def_registry.h 为准；
// Tiling key 使用 add_custom_tiling.h 中的 TILING_KEY_DEF。
// =============================================================================
REGISTER_OP_WITH_TILING(OP_NAME,
                        AddCustomInferShape,
                        AddCustomInferDataType,
                        AddCustomInferFormat,
                        AddCustomCalculateTilingEntry,
                        TILING_KEY_DEF);

}  // namespace ge
