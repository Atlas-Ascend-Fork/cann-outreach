/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Host 侧实现。
 *
 * 实现内容：
 *  1. InferShape    : 推断输出 z 的形状（与输入 x 相同，2D [N2, N1]）。
 *  2. InferDataType : 推断输出 z 的数据类型（float16）。
 *  3. Tiling        : 计算分块参数，填充 AddCustomTiling。
 *
 * 最后通过 REGISTER_OPERATOR 将算子注册到 CANN GE 框架。
 */
#include "add_custom.h"

#include <cstddef>
#include <cstdint>

#include "tiling/platform.h"
#include "utils/log_util.h"

namespace ge {

namespace {
//! 每个计算块最多处理的 float16 元素数（满块大小，Kernel 侧按此申请 UB）。
constexpr uint32_t kMaxBlockDim = 4096;
}  // namespace

// ---------------------------------------------------------------------------
// InferShape: 逐元素加法，输出 z 的形状与输入 x 一致（不广播）。
// ---------------------------------------------------------------------------
Status AddCustomImpl::InferShape(const NetInputList &inputs, NetOutputList &outputs) {
    if (inputs.size() != 2 || outputs.size() != 1) {
        GE_LOG_ERROR(log(LogPatternType::OP_HOST), "add_custom: 需要 2 个输入、1 个输出");
        return FAILED;
    }

    const auto &xDesc = inputs[0]->GetTensorDesc();
    const auto &yDesc = inputs[1]->GetTensorDesc();

    // 逐元素加法要求两个输入形状完全一致
    if (xDesc.GetShape() != yDesc.GetShape()) {
        GE_LOG_ERROR(log(LogPatternType::OP_HOST), "add_custom: 输入 x 与 y 的形状不一致");
        return FAILED;
    }

    // 输出 z 与 x 同形、同格式（ND）、同类型（float16）
    outputs[0]->SetTensorDesc(TensorDesc(xDesc.GetShape(), DT_FLOAT16, FORMAT_ND));
    return SUCCESS;
}

// ---------------------------------------------------------------------------
// InferDataType: 输出数据类型与输入一致，为 float16。
// ---------------------------------------------------------------------------
Status AddCustomImpl::InferDataType(const NetInputList &inputs, NetOutputList &outputs) {
    if (inputs.size() != 2 || outputs.size() != 1) {
        GE_LOG_ERROR(log(LogPatternType::OP_HOST), "add_custom: 需要 2 个输入、1 个输出");
        return FAILED;
    }

    if (inputs[0]->GetTensorDesc().GetDataType() != DT_FLOAT16 ||
        inputs[1]->GetTensorDesc().GetDataType() != DT_FLOAT16) {
        GE_LOG_ERROR(log(LogPatternType::OP_HOST), "add_custom: 仅支持 float16 输入");
        return FAILED;
    }

    outputs[0]->SetTensorDesc(TensorDesc(outputs[0]->GetTensorDesc().GetShape(),
                                         DT_FLOAT16, FORMAT_ND));
    return SUCCESS;
}

// ---------------------------------------------------------------------------
// Tiling: 按满块大小切分待处理元素，填充 AddCustomTiling。
// ---------------------------------------------------------------------------
Status AddCustomImpl::Tiling(const TilingData &tiling, TilingData &tilingData,
                             const std::vector<Tensor> &inputTensors,
                             const std::vector<Tensor> &outputTensors,
                             const TilingContext &context) {
    (void)tiling;
    (void)outputTensors;
    (void)context;

    if (inputTensors.size() != 2) {
        GE_LOG_ERROR(log(LogPatternType::OP_HOST), "add_custom: Tiling 需要 2 个输入张量");
        return FAILED;
    }

    const auto &xShape = inputTensors[0].GetShape();
    if (xShape.GetDimNum() != 2) {
        GE_LOG_ERROR(log(LogPatternType::OP_HOST), "add_custom: 输入必须为 2 维 [N2, N1]");
        return FAILED;
    }

    const uint64_t n2 = xShape.GetDimSize(0);
    const uint64_t n1 = xShape.GetDimSize(1);
    const uint64_t total = n2 * n1;
    if (total == 0) {
        GE_LOG_ERROR(log(LogPatternType::OP_HOST), "add_custom: 输入元素数为 0");
        return FAILED;
    }

    // 按满块大小切分（与 scripts/test_add_custom.py 中的 tiling_split 保持一致）
    uint64_t blockDim = kMaxBlockDim;
    if (blockDim > total) {
        blockDim = total;
    }
    const uint64_t blockNum = (total + blockDim - 1) / blockDim;
    const uint64_t tailBlockDim = total - (blockNum - 1) * blockDim;

    auto *tilingData = static_cast<optiling::add_custom::AddCustomTiling *>(&tilingData);
    tilingData->blockNum = static_cast<uint32_t>(blockNum);
    tilingData->blockDim = static_cast<uint32_t>(blockDim);
    tilingData->tailBlockDim = static_cast<uint32_t>(tailBlockDim);

    return SUCCESS;
}

}  // namespace ge

// ---------------------------------------------------------------------------
// 注册算子：将 add_custom 的 InferShape / InferDataType / Tiling 注册到 GE。
// 算子符号名与 op_host/add_custom.json 中的 op_name 保持一致。
// ---------------------------------------------------------------------------
REGISTER_OPERATOR(add_custom, AddCustomImpl);
