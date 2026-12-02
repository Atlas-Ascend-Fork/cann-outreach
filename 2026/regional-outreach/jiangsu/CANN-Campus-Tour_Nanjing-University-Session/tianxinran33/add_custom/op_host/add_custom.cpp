#include "add_custom_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "runtime/executor/kernel_arg.h"

using namespace ge;

namespace ops {

/**
 * add_custom host 侧实现
 * 输入：x, y —— float16, ND 格式, 2 维 [N2, N1]
 * 输出：z = x + y
 */

static constexpr uint32_t DIM_2 = 2;
static constexpr uint32_t MAX_TILE_NUM = 32;

// ---------------- Shape 推导 ----------------
static ge::graphStatus InferShapeFunc(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 要求 2 维输入
    if (xShape->GetDimNum() != DIM_2 || yShape->GetDimNum() != DIM_2) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// ---------------- Dtype 推导 ----------------
static ge::graphStatus InferDtypeFunc(gert::InferDtypeContext* context)
{
    context->SetOutputDesc(0, context->GetInputDesc(0));
    return ge::GRAPH_SUCCESS;
}

// ---------------- Tiling 计算 ----------------
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    AddCustomTilingData tiling;
    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 计算元素总数 N2 * N1
    uint32_t totalLength = 1;
    for (int64_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }
    tiling.totalLength = totalLength;
    tiling.tileNum = MAX_TILE_NUM;

    context->SetTilingKey(0);
    context->SetBlockDim(1);  // 单核即可处理完整 2 维张量

    gert::TilingData* tilingData = context->GetRawTilingData();
    if (tilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData->SetDataSize(sizeof(AddCustomTilingData));
    errno_t ret = memcpy_s(tilingData->GetData(), tilingData->GetCapacity(),
                           &tiling, sizeof(AddCustomTilingData));
    if (ret != EOK) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ---------------- 算子注册 ----------------
IMPL_OP(add_custom)
    .InferShape(InferShapeFunc)
    .InferDtype(InferDtypeFunc)
    .Tiling(TilingFunc);

}  // namespace ops
