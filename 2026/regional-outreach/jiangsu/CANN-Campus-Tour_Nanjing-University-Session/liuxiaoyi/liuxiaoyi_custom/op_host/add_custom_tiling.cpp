#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_util.h"

using namespace ge;
namespace optiling {

const uint32_t BLOCK_SIZE = 32; // 单位字节，float16 单个元素 2 字节
const uint32_t BUFFER_NUM = 2;  // double buffer

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;
    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();
    uint32_t dataTypeSize = 2; // float16

    // 每个缓存 buffer 的可用字节数（UB 总大小的 1/(2*BUFFER_NUM)，保守取 1/4）
    uint32_t ubSize;
    auto platformInfo = platform_ascendc::PlatformInfoManager::Instance().GetPlatformInfoWithSocVersion(
        context->GetPlatformSocVersion());
    ubSize = platformInfo.getUbSize() / 2 / BUFFER_NUM;

    uint32_t alignedLength = ubSize / (BLOCK_SIZE * dataTypeSize) * (BLOCK_SIZE * dataTypeSize) / dataTypeSize;
    uint32_t tileNum = (totalLength + alignedLength - 1) / alignedLength;
    context->SetBlockDim(BUFFER_NUM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);
    tiling.set_alignedLength(alignedLength);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace AscendC {
IMPL_OP(AddCustom).Tiling(optiling::TilingFunc);
} // namespace AscendC
