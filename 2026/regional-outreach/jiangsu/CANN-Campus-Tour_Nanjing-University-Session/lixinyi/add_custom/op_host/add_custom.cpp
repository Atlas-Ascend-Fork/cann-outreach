/**
 * add_custom 算子 Host 侧实现
 *
 * 功能：对两个 shape 为 [N2, N1]、dtype 为 float16、format 为 ND 的张量
 *       执行逐元素加法 z = x + y。
 *
 * 本文件包含：
 *   1. Shape 推导（InferShape）
 *   2. 数据类型推导（InferDataType）
 *   3. Tiling 计算（TilingFunc）
 *   4. 算子注册（IMPL_OP）
 */

#include "add_custom_tiling.h"

#include "register/op_impl_registry.h"
#include "register/op_def_registry.h"

static constexpr uint32_t DIM_2 = 2;   // 本算子只支持二维 shape [N2, N1]

/**
 * Shape 推导：z 与 x、y 同 shape，要求 x/y/z shape 一致
 */
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (*xShape != *yShape) {
        // x 与 y 的 shape 必须一致
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != DIM_2) {
        // 本算子仅支持二维 shape [N2, N1]
        return ge::GRAPH_FAILED;
    }

    gert::Shape *zShape = context->GetOutputShape(0);
    if (zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

/**
 * 数据类型推导：x/y/z 均为 float16
 */
static ge::graphStatus InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

/**
 * Tiling 计算：
 *   totalLength = N2 * N1，即张量元素总数
 *   tileNum     = 1，即单核一次完成全部计算（simple 模式）
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t totalLength = 1;
    for (int64_t i = 0; i < xShape->GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(xShape->GetDim(i));
    }

    AddCustomTilingData tiling;
    tiling.totalLength = totalLength;
    tiling.tileNum = 1;

    context->SetBlockDim(1);

    gert::RawTilingData *rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (sizeof(tiling) > rawTilingData->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }
    memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(),
             &tiling, sizeof(tiling));
    rawTilingData->SetDataSize(sizeof(tiling));
    return ge::GRAPH_SUCCESS;
}

namespace ops {
IMPL_OP(AddCustom)
    .InferShape(InferShapeFunc)
    .InferDataType(InferDataTypeFunc)
    .Tiling(TilingFunc);
}  // namespace ops
