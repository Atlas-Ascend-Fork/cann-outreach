/*
 * atanh 算子 Host 侧实现：形状推导、数据类型推导与 Tiling 计算
 * 输入：x —— float16，ND 格式，4 维形状 [N4, N3, N2, N1]
 * 输出：y —— float16，与 x 同形状
 * 功能：y = atanh(x)，即反双曲正切 y = 0.5 * ln((1 + x) / (1 - x))
 */
#include "register/op_registry.h"
#include "atanh_tiling.h"

using namespace ge;

namespace {

constexpr uint32_t INPUT_INDEX_X = 0;
constexpr uint32_t OUTPUT_INDEX_Y = 0;
constexpr uint32_t ATANH_DIM_NUM = 4; // 固定 4 维 [N4, N3, N2, N1]

// 形状推导：输出形状与输入完全一致（逐元素算子）
static graphStatus AtanhInferShapeFunc(gert::InferShapeContext *context)
{
    gert::Shape *x_shape = context->GetInputShape(INPUT_INDEX_X);
    gert::Shape *y_shape = context->GetOutputShape(OUTPUT_INDEX_Y);
    if (x_shape == nullptr || y_shape == nullptr) {
        return GRAPH_FAILED;
    }
    if (x_shape->GetDimNum() != ATANH_DIM_NUM) {
        // 本算子约束为 4 维形状 [N4, N3, N2, N1]
        return GRAPH_FAILED;
    }
    *y_shape = *x_shape;
    return GRAPH_SUCCESS;
}

// 数据类型推导：输入输出均为 float16
static graphStatus AtanhInferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(OUTPUT_INDEX_Y, context->GetInputDataType(INPUT_INDEX_X));
    return GRAPH_SUCCESS;
}

} // namespace

namespace optiling {

constexpr uint32_t DIM_NUM_4 = 4;
constexpr uint32_t FLOAT16_SIZE = 2;               // float16 每元素 2 字节
constexpr uint32_t BLOCK_SIZE_BYTES = 32;          // 当前架构最小对齐块 32B
constexpr uint32_t ELEMENTS_PER_BLOCK = BLOCK_SIZE_BYTES / FLOAT16_SIZE; // 16 个 fp16

// Tiling 计算：按核数切分总元素数，并按块对齐划分每次处理的 tile
static graphStatus AtanhTilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape *x_shape = context->GetInputShape(INPUT_INDEX_X);
    if (x_shape == nullptr || x_shape->GetDimNum() != DIM_NUM_4) {
        return GRAPH_FAILED;
    }

    // 4 维形状 [N4, N3, N2, N1] 拉平后的总元素数
    uint64_t totalLength = 1;
    for (uint32_t i = 0; i < DIM_NUM_4; i++) {
        totalLength *= static_cast<uint64_t>(x_shape->GetDim(i));
    }

    AtanhTilingData tiling;
    tiling.set_totalLength(static_cast<uint32_t>(totalLength));
    tiling.set_tileLength(static_cast<uint32_t>(totalLength));
    tiling.set_lastTileLength(static_cast<uint32_t>(totalLength));

    context->SetTilingKey(0); // 单 key：无需多分支 kernel
    context->SetBlockDim(1);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    return GRAPH_SUCCESS;
}

} // namespace optiling

// 注册算子
IMPL_OP(Atanh)
    .InferShape(AtanhInferShapeFunc)
    .InferDataType(AtanhInferDataTypeFunc);

namespace optiling {
IMPL_OP_TILING(Atanh)
    .Tiling(AtanhTilingFunc)
    .TilingData<AtanhTilingData>();
} // namespace optiling
