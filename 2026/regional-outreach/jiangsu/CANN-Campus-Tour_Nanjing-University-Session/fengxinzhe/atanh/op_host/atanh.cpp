/*
 * atanh 算子 - host 侧实现
 * 解析输入 shape/ dtype，计算 tiling，并注册算子。
 */
#include "register/op_def_registry.h"
#include "gert/gert_shape.h"
#include "tiling/tiling_api.h"
#include "atanh_tiling.h"
#include "build.h"

using namespace ge;
using namespace gert;

namespace ops {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入为 4 维 [N4, N3, N2, N1]，ND 格式按元素总数处理
    auto xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto xOrigin = xShape->GetOriginShape();
    uint32_t totalLength = 1;
    for (size_t i = 0; i < xOrigin.GetDimNum(); i++) {
        uint32_t dim = xOrigin.GetDim(i) < 0 ? 1 : xOrigin.GetDim(i);
        totalLength *= dim;
    }

    // tileLength：对齐 ATANH_TILE_ALIGN_ELEMS 个元素（float16 下 32B 对齐），
    // 单次最多 ATANH_TILE_MAX_ELEMS 个元素
    uint32_t tileLength = (totalLength + (ATANH_TILE_ALIGN_ELEMS - 1)) / ATANH_TILE_ALIGN_ELEMS * ATANH_TILE_ALIGN_ELEMS;
    if (tileLength > ATANH_TILE_MAX_ELEMS) {
        tileLength = ATANH_TILE_MAX_ELEMS;
    }

    AtanhTilingData tilingData;
    tilingData.totalLength = totalLength;
    tilingData.tileLength = tileLength;

    auto tilingBuffer = context->GetRawTilingData();
    if (tilingBuffer == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (tilingBuffer->AppendData(&tilingData, sizeof(tilingData)) != sizeof(tilingData)) {
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(ATANH_BLOCK_DIM); // 多核扩展见 build.h
    context->SetTilingKey(1);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    auto xShape = context->GetInputShape(0);
    auto yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    yShape->SetOriginShape(xShape->GetOriginShape());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(Atanh)
    .InferShape(InferShapeFunc)
    .Tiling(TilingFunc);

} // namespace ops
