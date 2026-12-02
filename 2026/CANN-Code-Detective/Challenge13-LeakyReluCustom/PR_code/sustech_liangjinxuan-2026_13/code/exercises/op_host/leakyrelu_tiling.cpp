#include <algorithm>
#include <cmath>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"

namespace optiling {
static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* desc = context->GetInputDesc(0);
    const auto* shape = context->GetInputShape(0);
    const auto* attrs = context->GetAttrs();
    auto* platformInfo = context->GetPlatformInfo();
    auto* data = context->GetTilingData<LeakyreluTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!desc || !shape || !attrs || !platformInfo || !data || !workspace) return ge::GRAPH_FAILED;
    const auto dtype = desc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) return ge::GRAPH_FAILED;
    const float* slope = attrs->GetAttrPointer<float>(0);
    if (slope == nullptr || !std::isfinite(*slope)) return ge::GRAPH_FAILED;

    int64_t total = 1;
    const auto& storage = shape->GetStorageShape();
    for (size_t i = 0; i < storage.GetDimNum(); ++i) {
        const int64_t dim = storage.GetDim(i);
        if (dim < 0 || (dim != 0 && total > std::numeric_limits<int64_t>::max() / dim)) {
            return ge::GRAPH_FAILED;
        }
        total *= dim;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (cores <= 0 || ubBytes <= 1024) return ge::GRAPH_FAILED;
    const int64_t itemBytes = dtype == ge::DT_FLOAT ? 4 : 2;
    const int64_t align = 32 / itemBytes;
    // Two double-buffered queues plus four FP32 scratch tensors per tile.
    const uint64_t available = (ubBytes - 1024) / (4 * itemBytes + 4 * sizeof(float));
    const int64_t tileLimit = static_cast<int64_t>(std::min<uint64_t>(4096, available)) / align * align;
    if (tileLimit == 0 || total > std::numeric_limits<int64_t>::max() - align) return ge::GRAPH_FAILED;
    *data = LeakyreluTilingData{};
    data->totalNum = total;
    data->negativeSlope = *slope;
    workspace[0] = 0;
    uint32_t blocks = 1;
    if (total > 0) {
        const int64_t wanted = std::min(cores, total / 1024 + (total % 1024 != 0));
        const int64_t perCore = total / wanted + (total % wanted != 0);
        data->blockFactor = (perCore / align + (perCore % align != 0)) * align;
        data->ubFactor = std::min(data->blockFactor, tileLimit);
        blocks = static_cast<uint32_t>(total / data->blockFactor + (total % data->blockFactor != 0));
    }
    context->SetBlockDim(blocks);
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ?
        GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
struct LeakyreluCompileInfo {};
IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);
}
