/*
 * atanh 算子 Host 侧实现
 * 功能：对 float16 类型的 4 维输入 [N4, N3, N2, N1]（ND 格式）逐元素计算反双曲正切，
 *      y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))，输出形状、类型与输入一致。
 */
#include "register/op_def.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstring>

#include "atanh_tiling.h"

using namespace ge;

namespace ops {

constexpr uint32_t INPUT_DIM_NUM = 4;   // 4 维：[N4, N3, N2, N1]
constexpr uint32_t BLOCK_SIZE = 32;     // 单位：字节，Ascend 最小块
constexpr uint32_t TYPE_SIZE = 2;       // float16 字节数
constexpr uint32_t ELEMS_PER_BLOCK = BLOCK_SIZE / TYPE_SIZE;  // 16 个元素 = 32B
constexpr uint32_t MAX_TILE_LENGTH = 8192;                    // 单次循环最大处理元素数
constexpr uint32_t BUFFER_NUM = 2;                            // double buffer

// ---------------- Shape 推导：输出形状 = 输入形状 ----------------
static graph::Status InferShapeAtanh(gert::InferShapeContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    gert::Shape *outputShape = context->GetOutputShape(0);
    if (inputShape == nullptr || outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

// ---------------- 数据类型推导：输出 = 输入（float16） ----------------
static ge::graphStatus InferDataTypeAtanh(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

// ---------------- Tiling：切分数据到多个 AI Core / 多次循环 ----------------
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape &storageShape = inputShape->GetStorageShape();
    if (storageShape.GetDimNum() != INPUT_DIM_NUM) {
        // 本题约束：输入必须是 4 维 [N4, N3, N2, N1]
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = static_cast<uint32_t>(storageShape.GetShapeSize());
    if (totalLength == 0) {
        return ge::GRAPH_FAILED;
    }

    // 平台核数
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t blockDim = ascendcPlatform.GetCoreNumAiv();
    if (blockDim == 0) {
        blockDim = 1;
    }
    if (blockDim > totalLength) {
        blockDim = totalLength;
    }

    // 每个 Core 均分数据，并向上对齐到 16 元素（32B）
    uint32_t perCoreLength = (totalLength + blockDim - 1) / blockDim;
    perCoreLength = (perCoreLength + ELEMS_PER_BLOCK - 1) / ELEMS_PER_BLOCK * ELEMS_PER_BLOCK;

    // 单次循环长度：不超过 MAX_TILE_LENGTH 且按 16 对齐
    uint32_t tileLength = perCoreLength;
    if (tileLength > MAX_TILE_LENGTH) {
        tileLength = MAX_TILE_LENGTH;
    }
    tileLength = (tileLength + ELEMS_PER_BLOCK - 1) / ELEMS_PER_BLOCK * ELEMS_PER_BLOCK;

    AtanhTilingData tilingData;
    tilingData.totalLength = totalLength;
    tilingData.perCoreLength = perCoreLength;
    tilingData.tileLength = tileLength;
    tilingData.bufferNum = BUFFER_NUM;

    gert::TilingData *rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    errno_t ret = memcpy_s(rawTiling->GetData(), rawTiling->GetDataSize(),
                           &tilingData, sizeof(AtanhTilingData));
    if (ret != EOK) {
        return ge::GRAPH_FAILED;
    }
    rawTiling->SetDataSize(sizeof(AtanhTilingData));

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);

    // 系统预留 workspace
    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = 16 * 1024 * 1024;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(Atanh)
    .InferShape(InferShapeAtanh)
    .InferDataType(InferDataTypeAtanh)
    .Tiling(TilingFunc);

}  // namespace ops
