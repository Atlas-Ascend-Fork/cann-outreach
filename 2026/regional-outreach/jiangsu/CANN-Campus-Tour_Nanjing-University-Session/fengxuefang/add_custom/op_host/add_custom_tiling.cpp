#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace optiling {

const uint32_t BLOCK_DIM = 1;
const uint32_t TILE_LENGTH = 2048;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 计算张量元素总数，Shape 为 2 维 [N2, N1]
    const gert::StorageShape *xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(xShape->GetStorageShape().GetDim(i));
    }

    // 单次处理 TILE_LENGTH 个元素，计算循环次数
    uint32_t tileNum = (totalLength + TILE_LENGTH - 1) / TILE_LENGTH;

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);

    context->SetBlockDim(BLOCK_DIM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling
