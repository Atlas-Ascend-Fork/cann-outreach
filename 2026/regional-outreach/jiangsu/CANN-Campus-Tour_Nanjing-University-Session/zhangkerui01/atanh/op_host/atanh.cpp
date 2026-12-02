/*
 * atanh 算子 Host 侧实现
 *
 * 功能：对 4 维 float16 张量逐元素计算反双曲正切
 *       y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
 *
 * 包含：Shape 推导、DataType 推导、Tiling 计算、算子注册
 */
#include "atanh_tiling.h"

#include "register/op_registry.h"
#include "tiling/platform/platform.h"
#include "tiling/tiling_api.h"

namespace ops {

// Shape 推导：输出形状与输入形状一致，要求输入为 4 维
static ge::graphStatus AtanhInferShape(gert::InferShapeContext *context)
{
    const gert::StorageShape *inShape = context->GetInputShape(0);
    if (inShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const size_t dimNum = inShape->GetStorageShape().GetDimNum();
    if (dimNum != 4) {
        // 本算子约定输入形状为 4 维 [N4, N3, N2, N1]
        return ge::GRAPH_FAILED;
    }

    context->SetOutputShape(0, inShape->GetStorageShape());
    return ge::GRAPH_SUCCESS;
}

// DataType 推导：输出为 float16
static ge::graphStatus AtanhInferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

} // namespace ops

namespace optiling {

static constexpr uint32_t MAX_TILE_LENGTH = 4096; // 单次 UB 计算的最大元素个数（按 16 对齐后）

// Tiling 计算：按 AI Core 数量对元素做多核切分，再按 UB 容量做内部循环切分
static ge::graphStatus AtanhTilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *inShape = context->GetInputShape(0);
    if (inShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 计算元素总数
    uint32_t totalLength = 1;
    auto shape = inShape->GetStorageShape();
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(shape.GetDim(i));
    }

    // 获取平台 AI Core（Vector）核数
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }
    uint32_t blockDim = (totalLength < coreNum) ? totalLength : coreNum;
    if (blockDim == 0) {
        blockDim = 1;
    }

    // 单核均分（向上取整）：核 idx 处理 [idx * blockLength, min(totalLength, (idx + 1) * blockLength))
    uint32_t blockLength = (totalLength + blockDim - 1) / blockDim;

    // 单核内部按 tileLength 分块循环，tileLength 按 16 元素对齐（fp16 向量指令对齐要求）
    uint32_t tileLength = (blockLength < MAX_TILE_LENGTH) ? blockLength : MAX_TILE_LENGTH;
    tileLength = (tileLength + 15) / 16 * 16;
    uint32_t tileNum = (blockLength + tileLength - 1) / tileLength;
    uint32_t lastTileLength = blockLength - (tileNum - 1) * tileLength;

    AtanhTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_blockLength(blockLength);
    tiling.set_tileNum(tileNum);
    tiling.set_tileLength(tileLength);
    tiling.set_lastTileLength(lastTileLength);

    context->SetBlockDim(blockDim);

    tiling.SaveToBuffer(context->RawTilingData()->GetData(), context->RawTilingData()->GetCapacity());
    context->RawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

// 算子注册：算子类型为 atanh，一个输入 x，一个输出 y
IMPL_OP(atanh)
    .InferShape(AtanhInferShape)
    .InferDataType(AtanhInferDataType)
    .Tiling(optiling::AtanhTilingFunc);

} // namespace ops
