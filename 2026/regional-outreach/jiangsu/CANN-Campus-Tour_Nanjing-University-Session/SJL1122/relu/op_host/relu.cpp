/**
 * @file relu.cpp
 * @brief Relu 算子 Host 侧实现：Shape 推导、数据类型推导与 Tiling
 *
 * 算子规格：
 *   - 算子名称：Relu
 *   - 输入/输出：1 输入（x）、1 输出（y）
 *   - Shape：4 维 [N4, N3, N2, N1]，输出 shape 与输入一致
 *   - 数据类型：float16
 *   - 数据格式：ND
 */
#include "register/op_registry.h"
#include "platform/platform_ascendc.h"
#include "relu_tiling.h"

using namespace ge;

namespace ops {

constexpr uint32_t K_TILE_LENGTH = 1024;  // 每个分片处理的元素个数（需为 128 的倍数）

// Shape 推导：输出 shape 与输入完全一致（4D [N4, N3, N2, N1]）
static graphStatus ReluInferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return GRAPH_FAILED;
    }
    *yShape = *xShape;
    return GRAPH_SUCCESS;
}

// 数据类型推导：输出数据类型与输入一致（float16）
static graphStatus ReluInferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

// Tiling：按 AI Core 数量对元素总数做两级切分（core -> tile）
static graphStatus ReluTilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0)->GetStorageShape();
    uint32_t totalNum = 1;
    for (uint32_t i = 0; i < xShape->GetDimNum(); ++i) {
        totalNum *= static_cast<uint32_t>(xShape->GetDim(i));
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t maxCoreNum = platform.GetCoreNumAiv();
    if (maxCoreNum == 0) {
        maxCoreNum = 1;
    }

    // 每个核至少分到 8 个元素，避免启用多余核空转
    uint32_t usedCoreNum = (totalNum + 7) / 8;
    usedCoreNum = (usedCoreNum > maxCoreNum) ? maxCoreNum : usedCoreNum;
    if (usedCoreNum == 0) {
        usedCoreNum = 1;
    }

    // 每核基准块长（向上取整），最后一个核处理剩余元素
    uint32_t blockLength = (totalNum + usedCoreNum - 1) / usedCoreNum;
    uint32_t tileNum = (blockLength + K_TILE_LENGTH - 1) / K_TILE_LENGTH;
    uint32_t tailLength = blockLength - (tileNum - 1) * K_TILE_LENGTH;

    ReluTilingData tiling;
    tiling.set_totalNum(totalNum);
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_blockLength(blockLength);
    tiling.set_tileNum(tileNum);
    tiling.set_tileLength(K_TILE_LENGTH);
    tiling.set_tailLength(tailLength);

    context->SetBlockDim(usedCoreNum);
    tiling.SaveToBuffer(context->GetRawTilingDataPointer(), context->GetRawTilingDataSize());
    return GRAPH_SUCCESS;
}

// 注册 Relu 算子的推导函数与 Tiling 函数
IMPL_OP(Relu)
    .InferShape(ReluInferShapeFunc)
    .InferDataType(ReluInferDataTypeFunc)
    .Tiling(ReluTilingFunc);

}  // namespace ops
