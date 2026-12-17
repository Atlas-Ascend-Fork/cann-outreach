/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul host tiling.
 */
#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {
constexpr int64_t kGranuleBytes = 256;
constexpr int64_t kTargetCores = 16;
constexpr int64_t kTargetElemsPerCore = 3072;

static int64_t CountElements(const gert::Shape& shape)
{
    int64_t count = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim <= 0 || count > std::numeric_limits<int64_t>::max() / dim) {
            return 0;
        }
        count *= dim;
    }
    return count;
}

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    const auto* first = context->GetInputDesc(0);
    const auto* firstShape = context->GetInputShape(0);
    auto* platformInfo = context->GetPlatformInfo();
    if (first == nullptr || firstShape == nullptr || platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = first->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const auto& storageShape = firstShape->GetStorageShape();
    const int64_t totalElems = CountElements(storageShape);
    if (totalElems == 0) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 1; i < 3; ++i) {
        const auto* input = context->GetInputDesc(i);
        const auto* shape = context->GetInputShape(i);
        if (input == nullptr || input->GetDataType() != dtype || shape == nullptr ||
            shape->GetStorageShape() != storageShape) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto* output = context->GetOutputDesc(0);
    const auto* outputShape = context->GetOutputShape(0);
    const auto* attrs = context->GetAttrs();
    const auto* value = attrs == nullptr ? nullptr : attrs->GetFloat(0);
    if (output == nullptr || output->GetDataType() != dtype || outputShape == nullptr ||
        outputShape->GetStorageShape() != storageShape) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const bool isHalf = dtype == ge::DT_FLOAT16;
    const int64_t granule = kGranuleBytes / (isHalf ? 2 : 4);
    const int64_t groups = totalElems / granule;
    const int64_t tail = totalElems % granule;
    const int64_t targetCores = 1 + (totalElems - 1) / kTargetElemsPerCore;
    const int64_t cores = std::min({kTargetCores, targetCores, static_cast<int64_t>(platform.GetCoreNumAiv()),
                                    std::max<int64_t>(1, groups)});
    // FP32 uses four float slots. FP16 uses four half slots and two float slots.
    const int64_t ubGroups = ubSize / (16 * granule);
    auto* tiling = context->GetTilingData<AddcmulTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (cores <= 0 || ubGroups <= 0 || tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->groupsPerCore = groups / cores;
    tiling->extraCores = groups % cores;
    tiling->granuleElems = granule;
    const int64_t maxCoreGroups = tiling->groupsPerCore + (tiling->extraCores != 0 || tail != 0);
    tiling->tileElems = std::min(ubGroups, maxCoreGroups) * granule;
    tiling->value = value == nullptr ? 1.0f : *value;
    tiling->tailElems = tail;
    workspace[0] = 0;
    context->SetBlockDim(cores);
    context->SetTilingKey(isHalf ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
                                 : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};
IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);
} // namespace optiling
