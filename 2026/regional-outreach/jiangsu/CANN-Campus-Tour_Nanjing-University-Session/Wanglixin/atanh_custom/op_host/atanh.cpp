#include "atanh_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform.h"

static constexpr uint32_t TILE_LENGTH = 128; // 与 kernel 侧保持一致

// Tiling：根据输入 shape 计算切分参数
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AtanhTilingData tiling;

    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = 1;
    for (auto i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }
    uint32_t blockDim = 1; // 单核处理，可按需调整
    tiling.totalLength = totalLength;
    tiling.tileNum = totalLength / (TILE_LENGTH * blockDim);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(1);
    context->GetRawTilingData()->CopyFrom(&tiling);
    return ge::GRAPH_SUCCESS;
}

// Shape 推导：z 与 x 同形状
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(Atanh).InferShape(InferShapeFunc).Tiling(TilingFunc);
