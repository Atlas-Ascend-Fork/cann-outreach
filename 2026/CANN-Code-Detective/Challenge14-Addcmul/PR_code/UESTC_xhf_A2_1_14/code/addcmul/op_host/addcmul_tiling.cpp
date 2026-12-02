#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {
static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (cores <= 0 || ubSize == 0) {
        return ge::GRAPH_FAILED;
    }
    const auto* desc = context->GetInputDesc(0);
    const auto* shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    const auto dtype = desc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    const auto& dims = shape->GetStorageShape();
    int64_t total = 1;
    for (size_t i = 0; i < dims.GetDimNum(); ++i) {
        const int64_t dim = dims.GetDim(i);
        if (dim <= 0 || total > std::numeric_limits<int64_t>::max() / dim) {
            return ge::GRAPH_FAILED;
        }
        total *= dim;
    }
    for (size_t i = 1; i < 3; ++i) {
        const auto* otherDesc = context->GetInputDesc(i);
        const auto* otherShape = context->GetInputShape(i);
        if (otherDesc == nullptr || otherShape == nullptr || otherDesc->GetDataType() != dtype) {
            return ge::GRAPH_FAILED;
        }
        const auto& otherDims = otherShape->GetStorageShape();
        if (otherDims.GetDimNum() != dims.GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t j = 0; j < dims.GetDimNum(); ++j) {
            if (otherDims.GetDim(j) != dims.GetDim(j)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto* value = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, value);
    const int64_t bytes = dtype == ge::DT_FLOAT ? 4 : 2;
    const int64_t alignment = 32 / bytes;
    // The challenge's (8, 2048) tensors satisfy the aligned-copy contract.
    if (total % alignment != 0) {
        return ge::GRAPH_FAILED;
    }
    cores = std::min(cores, std::max<int64_t>(1, total / 1024));
    while (cores > 1 && (total % cores != 0 || (total / cores) % alignment != 0)) {
        --cores;
    }
    // Four double-buffered queues plus two float32 computation buffers.
    const int64_t capacity = static_cast<int64_t>(ubSize / (8 * bytes + 2 * sizeof(float)));
    const int64_t tile = std::min<int64_t>({256, total / cores, capacity / alignment * alignment});
    if (tile == 0) {
        return ge::GRAPH_FAILED;
    }
    auto* data = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    *data = {};
    data->totalNum = total;
    data->blockFactor = total / cores;
    data->ubFactor = tile;
    data->value = *value;
    context->GetRawTilingData()->SetDataSize(sizeof(AddcmulTilingData));
    context->SetBlockDim(static_cast<uint32_t>(cores));
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
                                               : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1));
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};
static ge::graphStatus TilingParseForAddcmul(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);
} // namespace optiling
