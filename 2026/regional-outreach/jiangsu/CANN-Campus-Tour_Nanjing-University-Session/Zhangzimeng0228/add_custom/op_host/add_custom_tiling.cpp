/**
 * host 侧 tiling 计算逻辑
 */
#include "add_custom_tiling.h"
#include "register/tilingdata_registry.h"
#include "tiling/platform/platform_util.h"

using namespace AscendC;

// 计算 tiling：按核数切分数据，并确定每核循环搬运次数
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xShape = context->GetInputShape(0);
    uint32_t totalLength = xShape->GetStorageShape().GetShapeSize();

    // 获取 AI Core 数量
    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t blockDim = platformInfo.GetCoreNumAiv();
    if (blockDim == 0) {
        blockDim = 1;
    }
    // 数据量不足时减少使用的核数
    if (totalLength < blockDim) {
        blockDim = 1;
    }

    // 每个核处理 totalLength/blockDim 个数据，一次搬运至少 32B 对齐的元素数
    uint32_t tileNum = 8;  // 每核固定循环 8 次，可按需调整
    TilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);

    context->SetBlockDim(blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

// 注册 tiling 函数
IMPL_OP(add_custom).Tiling(TilingFunc);
