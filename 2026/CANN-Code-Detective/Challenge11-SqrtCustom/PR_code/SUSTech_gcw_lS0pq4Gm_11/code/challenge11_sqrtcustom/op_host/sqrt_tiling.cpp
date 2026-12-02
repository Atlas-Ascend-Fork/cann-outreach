/*!
 * \file sqrt_tiling.cpp
 * \brief Sqrt 算子 Tiling 实现
 */
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/sqrt_tiling_data.h"
#include "../op_kernel/sqrt_tiling_key.h"
#include <algorithm>
#include <limits>
namespace optiling {
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t UB_ALIGNMENT_BYTES = 32;
constexpr uint64_t QUEUE_BUFFER_COUNT = 4;
constexpr uint64_t MAX_COPY_BYTES = 2097120;
static ge::graphStatus SqrtTilingFunc(gert::TilingContext* context)
{
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t coreNum = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(coreNum <= 0 || ubSize == 0, OP_LOGE(context, "Invalid platform resources"), return ge::GRAPH_FAILED);
    auto workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = WS_SYS_SIZE;
    auto tiling = context->GetTilingData<SqrtTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    auto desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    const auto dtype = desc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT, OP_LOGE(context, "Unsupported dtype"), return ge::GRAPH_FAILED);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const auto& shape = inputShape->GetStorageShape();
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        OP_CHECK_IF(dim < 0 || (dim != 0 && totalNum > std::numeric_limits<int64_t>::max() / dim), OP_LOGE(context, "Invalid shape"), return ge::GRAPH_FAILED);
        totalNum *= dim;
    }
    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t alignNum = UB_ALIGNMENT_BYTES / typeSize;
    const int64_t workloadCores = std::max<int64_t>(1, totalNum / MIN_SPLIT_THRESHOLD + (totalNum % MIN_SPLIT_THRESHOLD != 0));
    const int64_t targetCores = std::min(coreNum, workloadCores);
    const int64_t perCore = totalNum / targetCores + (totalNum % targetCores != 0);
    OP_CHECK_IF(perCore > std::numeric_limits<int64_t>::max() - alignNum, OP_LOGE(context, "Length overflow"), return ge::GRAPH_FAILED);
    const int64_t blockFactor = std::max<int64_t>(alignNum, ((perCore + alignNum - 1) / alignNum) * alignNum);
    const int64_t blockDim = std::max<int64_t>(1, totalNum / blockFactor + (totalNum % blockFactor != 0));
    const uint64_t oneBufferBytes = std::min(ubSize / QUEUE_BUFFER_COUNT, MAX_COPY_BYTES) / UB_ALIGNMENT_BYTES * UB_ALIGNMENT_BYTES;
    OP_CHECK_IF(oneBufferBytes < UB_ALIGNMENT_BYTES, OP_LOGE(context, "Insufficient UB"), return ge::GRAPH_FAILED);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = std::min<int64_t>(blockFactor, oneBufferBytes / typeSize);
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    const uint64_t key = dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_1);
    context->SetTilingKey(key);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForSqrt([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
struct SqrtCompileInfo {};
IMPL_OP_OPTILING(Sqrt).Tiling(SqrtTilingFunc).TilingParse<SqrtCompileInfo>(TilingParseForSqrt);
}
