#include "add_custom_tiling.h"
#include "runtime/kernel_rt.h"

namespace optiling {

constexpr uint32_t TILE_LENGTH = 1024;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;

    const gert::StorageShape *xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < xShape->GetStorageShape().GetDimNum(); ++i) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }

    uint32_t blockDim = 8;
    context->SetBlockDim(blockDim);

    tiling.set_totalLength(totalLength);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetSize());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {
static ge::RegisterOpTilingFunc("AddCustomTiling", optiling::TilingFunc);
} // namespace ge
