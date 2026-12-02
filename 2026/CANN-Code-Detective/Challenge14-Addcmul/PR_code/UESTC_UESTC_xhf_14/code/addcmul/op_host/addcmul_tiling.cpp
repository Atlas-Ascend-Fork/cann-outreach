#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"
namespace optiling {
static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) { return ge::GRAPH_FAILED; }
    auto* platform = context->GetPlatformInfo();
    auto* data = context->GetTilingData<AddcmulTilingData>();
    const auto* desc = context->GetInputDesc(0);
    const auto* shape = context->GetInputShape(0);
    const auto* attrs = context->GetAttrs();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!platform || !data || !desc || !shape || !attrs || !workspace) { return ge::GRAPH_FAILED; }
    const float* value = attrs->GetAttrPointer<float>(0);
    if (!value) { return ge::GRAPH_FAILED; }
    auto dtype = desc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) { return ge::GRAPH_FAILED; }
    const auto& dims = shape->GetStorageShape();
    for (size_t i = 1; i < 3; ++i) {
        auto* other = context->GetInputShape(i);
        auto* otherDesc = context->GetInputDesc(i);
        if (!other || !otherDesc || otherDesc->GetDataType() != dtype) { return ge::GRAPH_FAILED; }
        const auto& od = other->GetStorageShape();
        if (dims.GetDimNum() != od.GetDimNum()) { return ge::GRAPH_FAILED; }
        for (size_t d = 0; d < dims.GetDimNum(); ++d) {
            if (dims.GetDim(d) != od.GetDim(d)) { return ge::GRAPH_FAILED; }
        }
    }
    int64_t total = 1;
    for (size_t d = 0; d < dims.GetDimNum(); ++d) {
        const int64_t v = dims.GetDim(d);
        if (v < 0 || (v != 0 && total > (std::numeric_limits<int64_t>::max() - 1024) / v)) {
            return ge::GRAPH_FAILED;
        }
        total *= v;
    }
    platform_ascendc::PlatformAscendC info(platform);
    const int64_t cores = info.GetCoreNumAiv();
    uint64_t ub = 0;
    info.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    if (cores <= 0 || ub <= 256) { return ge::GRAPH_FAILED; }
    const int64_t bytes = dtype == ge::DT_FLOAT ? 4 : 2;
    const int64_t align = 32 / bytes;
    const int64_t blocks = std::max<int64_t>(1, std::min<int64_t>(cores, (total + 1023) / 1024));
    const int64_t block = std::max<int64_t>(align, ((total + blocks - 1) / blocks + align - 1) / align * align);
    // Four double-buffered queues plus four float scratch arrays.
    const int64_t capacity = std::min<uint64_t>(1024, (ub - 256) / (8 * bytes + 16)) / align * align;
    if (capacity <= 0) { return ge::GRAPH_FAILED; }
    data->totalNum = total;
    data->blockFactor = block;
    data->ubFactor = std::min(block, capacity);
    data->value = *value;
    data->reserved = 0;
    workspace[0] = 0;
    context->SetBlockDim(std::max<int64_t>(1, (total + block - 1) / block));
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
                                               : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForAddcmul(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct AddcmulCompileInfo {};
IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);
}
