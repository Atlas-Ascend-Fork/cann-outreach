#include "tiling/tiling_api.h"
#include "add_custom_tiling.h"

namespace optiling {

// Host tiling: split total elements evenly across AI Cores.
// x, y, z are 2-D [N2, N1] float16 ND tensors with identical shapes.
ge::graphStatus AddCustomTilingFunc(gert::TilingContext *context)
{
    auto shape = context->GetInputShape(0)->GetStorageShape();
    uint32_t totalLength = 1;
    for (int64_t i = 0; i < shape.GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(shape.GetDim(i));
    }

    uint32_t coreNum = 32;
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        coreNum = static_cast<uint32_t>(platformInfo->GetCoreNumAic());
    }
    if (coreNum == 0) {
        coreNum = 1;
    }
    // keep an integer number of tiles (TILE_LENGTH = 2048) on each core
    const uint32_t tileLength = 2048;
    uint32_t maxCoreNum = totalLength / (tileLength * 2);
    if (coreNum > maxCoreNum) {
        coreNum = maxCoreNum > 0 ? maxCoreNum : 1;
    }

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(totalLength / coreNum / tileLength);

    context->SetTilingKey(1);
    context->SetBlockDim(coreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
