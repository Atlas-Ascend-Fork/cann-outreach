/*!
 * \file silu_tiling.cpp
 * \brief Silu 算子 Tiling 实现
 */

#include <algorithm>
#include <cstdint>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint64_t MIN_ELEMENTS_PER_BLOCK = 2048;
constexpr uint64_t MAX_BLOCKS = 40;
constexpr uint64_t UB_RESERVED_BYTES = 2048;
constexpr uint64_t DMA_ALIGNMENT_BYTES = 32;

static uint64_t CeilDivU64(uint64_t value, uint64_t divisor)
{
    return value / divisor + (value % divisor != 0);
}

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* inputDesc = context->GetInputDesc(0);
    const auto* outputDesc = context->GetOutputDesc(0);
    const auto* inputShape = context->GetInputShape(0);
    const auto* outputShape = context->GetOutputShape(0);
    if (inputDesc == nullptr || outputDesc == nullptr || inputShape == nullptr || outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto dtype = inputDesc->GetDataType();
    if ((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) || outputDesc->GetDataType() != dtype ||
        inputDesc->GetStorageFormat() != ge::FORMAT_ND || outputDesc->GetStorageFormat() != ge::FORMAT_ND) {
        return ge::GRAPH_FAILED;
    }

    const auto& inputDims = inputShape->GetStorageShape();
    const auto& outputDims = outputShape->GetStorageShape();
    if (inputDims.GetDimNum() != outputDims.GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    uint64_t totalNum = 1;
    for (size_t i = 0; i < inputDims.GetDimNum(); ++i) {
        const int64_t dim = inputDims.GetDim(i);
        if (dim < 0 || dim != outputDims.GetDim(i) ||
            (dim != 0 && totalNum > static_cast<uint64_t>(INT64_MAX) / static_cast<uint64_t>(dim))) {
            return ge::GRAPH_FAILED;
        }
        totalNum *= static_cast<uint64_t>(dim);
    }

    const uint64_t elementBytes = dtype == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
    const uint64_t alignElements = DMA_ALIGNMENT_BYTES / elementBytes;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t availableAiv = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (availableAiv <= 0 || ubSize <= UB_RESERVED_BYTES) {
        return ge::GRAPH_FAILED;
    }

    uint64_t blockNum = 1;
    if (totalNum > 0) {
        const uint64_t workLimitedBlocks = CeilDivU64(totalNum, MIN_ELEMENTS_PER_BLOCK);
        blockNum = std::min<uint64_t>({static_cast<uint64_t>(availableAiv), MAX_BLOCKS, workLimitedBlocks});
    }
    const uint64_t blockFactor = CeilDivU64(CeilDivU64(totalNum, blockNum), alignElements) * alignElements;
    if (blockFactor > static_cast<uint64_t>(INT64_MAX)) {
        return ge::GRAPH_FAILED;
    }

    blockNum = totalNum == 0 ? 1 : CeilDivU64(totalNum, blockFactor);
    const uint64_t bytesPerElement = 2 * elementBytes + (dtype == ge::DT_FLOAT16 ? 2 * sizeof(float) : 0);
    const uint64_t maxTileElements = (ubSize - UB_RESERVED_BYTES) / bytesPerElement / alignElements * alignElements;
    if (maxTileElements == 0) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t ubFactor = std::min(blockFactor, maxTileElements);

    SiluTilingData* tiling = context->GetTilingData<SiluTilingData>();
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalNum = static_cast<int64_t>(totalNum);
    tiling->blockFactor = static_cast<int64_t>(blockFactor);
    tiling->ubFactor = static_cast<int64_t>(ubFactor);
    workspace[0] = WS_SYS_SIZE;
    context->SetBlockDim(static_cast<uint32_t>(blockNum));

    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling
