#include "add_custom_tiling.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    auto shape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (auto i = 0; i < shape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= shape->GetStorageShape().GetDim(i);
    }
    const uint32_t coreNum = 32; // 均分32核

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->blockLength = totalLength / coreNum;
    tiling->tileNum = 1;

    context->SetBlockDim(coreNum);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape; // 输出shape与输入x一致
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
IMPL_OP(add_custom).InferShape(InferShapeFunc).Tiling(optiling::TilingFunc);
} // namespace ops
