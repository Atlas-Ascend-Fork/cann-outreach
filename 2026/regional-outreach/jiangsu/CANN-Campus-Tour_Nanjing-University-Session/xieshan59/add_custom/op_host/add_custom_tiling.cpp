#include "log/log.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform.h"
#include "exe_graph/runtime/tiling_context.h"

using namespace ge;
using namespace AscendC;

namespace ops {

// 核内 TilingData 定义（host 侧声明，与 kernel 侧 GET_TILING_DATA 解析的结构保持一致）
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength)
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

// Shape 推导：z 与 x 的 shape 相同
static ge::graphStatus AddCustomInferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// Tiling 计算：按 核数*TILE_LENGTH 切分数据，totalLength 向上对齐到核数的整数倍
static ge::graphStatus AddCustomTilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = platformInfo.GetCoreNumAic();
    uint32_t tileLength = 1024; // 与 kernel 侧 TILE_LENGTH 一致

    uint32_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(xShape->GetDim(i));
    }
    // 向上对齐到 coreNum * tileLength 的整数倍，保证每个核的 blockLength 能被 TILE_LENGTH 整除
    uint32_t alignedLength = ((totalLength + coreNum * tileLength - 1) / (coreNum * tileLength)) * coreNum * tileLength;

    AddCustomTilingData *tilingData = context->GetTilingData<AddCustomTilingData>();
    if (tilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData->totalLength = alignedLength;

    context->SetBlockDim(coreNum);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

} // namespace ops

namespace ge {
// 注册自定义算子的 InferShape / Tiling
static graphStatus RegisterAddCustom()
{
    OpImplRegisterList()(gert::OpImplRegistry::GetInstance().GetOrCreateOpImpl("AddCustom", "Ascend910B"))
        .InferShape(ops::AddCustomInferShape)
        .Tiling(ops::AddCustomTilingFunc)
        .TilingParse<ops::AddCustomTilingData>([](gert::TilingContext *context) {
            return ge::GRAPH_SUCCESS;
        });
    return ge::GRAPH_SUCCESS;
}
} // namespace ge
