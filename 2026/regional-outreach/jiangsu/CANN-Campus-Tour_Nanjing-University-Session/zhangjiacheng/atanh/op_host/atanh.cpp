/**
 * atanh.cpp —— atanh 算子 Host 侧实现
 *
 * 包含：
 *   1. 算子原型注册（OpDef / OpInfo）
 *   2. Shape / dtype 推导函数
 *   3. Tiling 函数（按 4 维 Shape 计算元素总数并分块）
 *
 * 算子规格：
 *   - 名称: atanh
 *   - 输入: x, float16, 4 维 ND 格式 [N4, N3, N2, N1]
 *   - 输出: y, float16, 与输入同 Shape
 *   - 功能: y = atanh(x) = 0.5 * ln((1+x)/(1-x)，|x|<1）
 */
#include "atanh_tiling.h"
#include "register/op_impl_registry.h"
#include "register/op_kernel_registry.h"
#include "register/tilingdata_base.h"
#include "register/tiling_fn.h"
#include "tiling/tiling_api.h"

#include <aic_core.h>
#include <cstring>
#include <iostream>
#include <vector>

namespace atanh {

using namespace ge;

// ---------------------------------------------------------------------------
// Shape 推导：输出与输入 Shape 相同（逐元素算子）
// ---------------------------------------------------------------------------
static ge::graphStatus AtanhInferShape(const ge::OpDesc *opDesc, ge::Operator::ShapeDesc &output)
{
    if (opDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 4 维输入直接透传为输出 Shape
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// dtype 推导：输出与输入 dtype 相同（float16）
// ---------------------------------------------------------------------------
static ge::graphStatus AtanhInferDtype(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto inputDtype = context->GetInputDesc(0)->GetType();
    context->GetOutputDesc(0)->SetDataType(inputDtype);
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// Tiling 函数：根据输入 Shape 计算 AtanhTiling 参数
// ---------------------------------------------------------------------------
static ge::graphStatus AtanhTilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 获取输入 Shape（4 维）
    auto inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        std::cerr << "[AtanhTiling] input shape is null" << std::endl;
        return ge::GRAPH_FAILED;
    }

    const auto &shape = inputShape->GetStorageShape();
    if (shape.GetShapeSize() != 4) {
        std::cerr << "[AtanhTiling] expect 4 dims, got " << shape.GetShapeSize() << std::endl;
        return ge::GRAPH_FAILED;
    }

    // 计算元素总数
    uint64_t total = 1;
    for (auto dim : shape.GetShape()) {
        total *= static_cast<uint64_t>(dim);
    }
    if (total == 0) {
        std::cerr << "[AtanhTiling] empty input tensor" << std::endl;
        return ge::GRAPH_FAILED;
    }

    // half（float16）每元素 2 字节，256B 对齐 => 每块 128 个元素
    const uint32_t blockElements = ATANH_SINGLE_CORE_CALC_COUNT;
    uint32_t blockCount = static_cast<uint32_t>((total + blockElements - 1) / blockElements);

    // 填充 TilingData
    auto *tilingData = context->GetTilingData<AtanhTiling>();
    if (tilingData == nullptr) {
        std::cerr << "[AtanhTiling] tiling data allocation failed" << std::endl;
        return ge::GRAPH_FAILED;
    }

    std::memset(tilingData, 0, sizeof(AtanhTiling));
    tilingData->total = static_cast<uint32_t>(total);
    tilingData->blockCount = blockCount;
    tilingData->calcCount = blockElements;

    // 设置平台信息（单核处理，不分核）
    context->SetBlockDim(1);

    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// 算子信息注册（OpInfo）：声明输入输出参数、attr、dtype 等
// ---------------------------------------------------------------------------
static ge::graphStatus AtanhOpInfo(gert::OpInfoRegisterContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 注册输入 x（float16，4 维 ND）
    context->AddInput("x", ge::DT_FLOAT16, ge::FORMAT_ND);
    // 注册输出 y（float16，4 维 ND）
    context->AddOutput("y", ge::DT_FLOAT16, ge::FORMAT_ND);

    return ge::GRAPH_SUCCESS;
}

} // namespace atanh

// 注册算子原型与 Tiling 函数
REGISTER_OP_INFO(atanh, atanh::AtanhOpInfo);
REGISTER_OP_INFER_SHAPE(atanh, atanh::AtanhInferShape);
REGISTER_OP_INFER_DTYPE(atanh, atanh::AtanhInferDtype);
REGISTER_TILING_FN(atanh, atanh::AtanhTilingFunc);
