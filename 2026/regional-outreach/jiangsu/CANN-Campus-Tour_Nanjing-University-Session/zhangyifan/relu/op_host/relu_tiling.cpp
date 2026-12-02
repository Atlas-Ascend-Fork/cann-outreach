/**
 * Relu 算子 tiling 实现：按核数切分数据
 */
#include "relu_tiling.h"
#include "register/op_def.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_util.h"

using namespace ge;
namespace optiling {

constexpr uint32_t ALIGN_NUM = 16; // float16: 32B / 2B = 16 个元素对齐
constexpr uint32_t BUFFER_NUM = 2;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const auto *inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t totalNum = 1;
    for (size_t i = 0; i < inputShape->GetStorageShape().GetDimNum(); i++) {
        totalNum *= static_cast<uint32_t>(inputShape->GetStorageShape().GetDim(i));
    }

    // 计算可用核数
    auto platformInfo = platform_ascendc::PlatformAscendC::GetInstance();
    uint32_t coreNum = platformInfo.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }

    // 计算每个分片的元素数（对齐到 ALIGN_NUM）
    uint32_t tileLength = (totalNum + coreNum - 1) / coreNum;
    tileLength = (tileLength + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
    if (tileLength == 0) {
        tileLength = ALIGN_NUM;
    }

    // 考虑双 buffer，分片不能超过 UB 容量限制
    uint32_t maxTileLength = 8192; // 8192 * 2B * 2(buffer) = 32KB
    if (tileLength > maxTileLength) {
        tileLength = (maxTileLength + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
    }

    uint32_t tileNum = (totalNum + tileLength - 1) / tileLength;
    uint32_t lastTail = totalNum - (tileNum - 1) * tileLength;

    ReluTilingData tiling;
    tiling.set_totalNum(totalNum);
    tiling.set_tileNum(tileNum);
    tiling.set_tileLength(tileLength);
    tiling.set_lastTail(lastTail);
    context->SetTilingKey(1);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(coreNum);

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {
REGISTER_OP_TILING(Relu, optiling::TilingFunc);
} // namespace ops
