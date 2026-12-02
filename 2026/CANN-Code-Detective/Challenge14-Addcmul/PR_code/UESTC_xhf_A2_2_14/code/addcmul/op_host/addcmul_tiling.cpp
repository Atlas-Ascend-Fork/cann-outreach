#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {
static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    const auto* shape = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    const auto* attrs = context->GetAttrs();
    auto* platformInfo = context->GetPlatformInfo();
    auto* tiling = context->GetTilingData<AddcmulTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!shape || !desc || !attrs || !platformInfo || !tiling || !workspace) {
        return ge::GRAPH_FAILED;
    }
    const auto* value = attrs->GetAttrPointer<float>(0);
    const auto dtype = desc->GetDataType();
    if (!value || (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16)) {
        return ge::GRAPH_FAILED;
    }
    const auto& inputShape = shape->GetStorageShape();
    for (size_t index = 1; index < 3; ++index) {
        const auto* otherShape = context->GetInputShape(index);
        const auto* otherDesc = context->GetInputDesc(index);
        if (!otherShape || !otherDesc || otherDesc->GetDataType() != dtype) {
            return ge::GRAPH_FAILED;
        }
        const auto& other = otherShape->GetStorageShape();
        if (other.GetDimNum() != inputShape.GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t dim = 0; dim < inputShape.GetDimNum(); ++dim) {
            if (other.GetDim(dim) != inputShape.GetDim(dim)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    const int64_t total = inputShape.GetShapeSize();
    if (total < 0) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (cores <= 0 || ubSize < 3072) {
        return ge::GRAPH_FAILED;
    }
    const int64_t align = dtype == ge::DT_FLOAT ? 8 : 16;
    const int64_t blocks = std::min(cores, std::max<int64_t>(1, (total + 1023) / 1024));
    const int64_t perBlock = (total + blocks - 1) / blocks;
    const int64_t blockFactor = std::max(align, ((perBlock + align - 1) / align) * align);
    // Eight queue buffers plus three float scratch buffers fit below 64 B/element.
    // Keep 1 KiB free and align tile boundaries to a full 32-byte DMA block.
    const int64_t capacity = static_cast<int64_t>((ubSize - 1024) / 64 / 32 * 32);
    tiling->totalNum = total;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = std::min<int64_t>({blockFactor, capacity, 256});
    tiling->value = *value;
    context->GetRawTilingData()->SetDataSize(sizeof(AddcmulTilingData));
    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(1, (total + blockFactor - 1) / blockFactor)));
    context->SetTilingKey(dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForAddcmul(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
struct AddcmulCompileInfo {};
IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);
} // namespace optiling
