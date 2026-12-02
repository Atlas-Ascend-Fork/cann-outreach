/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 */

#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

constexpr int64_t DATA_BLOCK_BYTES = 32;
constexpr int64_t MIN_ELEMENTS_PER_CORE = 1024;
constexpr int64_t MAX_TILE_ELEMENTS = 2048;
constexpr uint64_t UB_RESERVED_BYTES = 1024;

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr ||
        context->GetInputDesc(0) == nullptr || context->GetInputShape(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = context->GetInputDesc(0)->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = context->GetInputShape(0)->GetStorageShape();
    for (size_t inputIndex = 1; inputIndex < 3; ++inputIndex) {
        const auto* desc = context->GetInputDesc(inputIndex);
        const auto* inputShape = context->GetInputShape(inputIndex);
        if (desc == nullptr || inputShape == nullptr || desc->GetDataType() != dtype) {
            return ge::GRAPH_FAILED;
        }
        const auto& other = inputShape->GetStorageShape();
        if (other.GetDimNum() != shape.GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
            if (other.GetDim(dim) != shape.GetDim(dim)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    const auto* attrs = context->GetAttrs();
    const float* value = attrs == nullptr ? nullptr : attrs->GetAttrPointer<float>(0);
    if (value == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int64_t totalNum = 1;
    for (size_t dimIndex = 0; dimIndex < shape.GetDimNum(); ++dimIndex) {
        const int64_t dim = shape.GetDim(dimIndex);
        if (dim < 0 || (dim != 0 && totalNum > std::numeric_limits<int64_t>::max() / dim)) {
            return ge::GRAPH_FAILED;
        }
        totalNum *= dim;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t coreNum = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (coreNum <= 0 || ubBytes <= UB_RESERVED_BYTES) {
        return ge::GRAPH_FAILED;
    }
    const int64_t elementBytes = dtype == ge::DT_FLOAT16 ? sizeof(uint16_t) : sizeof(float);
    const int64_t alignment = DATA_BLOCK_BYTES / elementBytes;
    // 四条双缓冲队列，半精度路径另有三路转换缓冲和一条缩放向量。
    const int64_t scratchBytes = dtype == ge::DT_FLOAT16 ? 4 * sizeof(float) : sizeof(float);
    const int64_t bytesPerElement = 8 * elementBytes + scratchBytes;
    const int64_t tileCapacity = std::min<uint64_t>(
        (ubBytes - UB_RESERVED_BYTES) / bytesPerElement, MAX_TILE_ELEMENTS);
    const int64_t alignedCapacity = tileCapacity / alignment * alignment;
    if (alignedCapacity == 0) {
        return ge::GRAPH_FAILED;
    }

    auto* tiling = context->GetTilingData<AddcmulTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t targetCores = std::min(coreNum, std::max<int64_t>(1, totalNum / MIN_ELEMENTS_PER_CORE));
    const int64_t perCore = totalNum / targetCores + (totalNum % targetCores != 0);
    const int64_t blocks = perCore / alignment + (perCore % alignment != 0);
    if (blocks > std::numeric_limits<int64_t>::max() / alignment) {
        return ge::GRAPH_FAILED;
    }
    const int64_t blockFactor = std::max<int64_t>(1, blocks) * alignment;
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = std::min(blockFactor, alignedCapacity);
    tiling->value = *value;
    workspace[0] = 0;
    const int64_t blockDim = totalNum / blockFactor + (totalNum % blockFactor != 0);
    context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(1, blockDim)));
    const uint32_t schMode = dtype == ge::DT_FLOAT16 ? ADDCMUL_TPL_SCH_MODE_0 : ADDCMUL_TPL_SCH_MODE_1;
    ASCENDC_TPL_SEL_PARAM(context, schMode);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
