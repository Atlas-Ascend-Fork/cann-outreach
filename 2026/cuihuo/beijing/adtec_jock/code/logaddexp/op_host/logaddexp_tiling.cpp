#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/logaddexp_tiling_data.h"
#include "../op_kernel/logaddexp_tiling_key.h"

namespace optiling {
namespace {
constexpr int64_t kAlign = 64;
constexpr int64_t kElementsPerCore = 1024;
constexpr int64_t kMaxTile = 6144;
constexpr int64_t kBytesPerElement = 3 * 2 * sizeof(float);

int64_t CeilDivLogaddexp(int64_t n, int64_t divisor)
{
    return n / divisor + (n % divisor != 0);
}
}

static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
{
    const auto* shape = context->GetInputShape(0);
    auto* platformInfo = context->GetPlatformInfo();
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* tiling = context->GetTilingData<LogaddexpTilingData>();
    if (!shape || !platformInfo || !workspace || !tiling) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const int64_t total = shape->GetStorageShape().GetShapeSize();
    const int64_t tileLimit = std::min<int64_t>(kMaxTile, ubBytes / kBytesPerElement / kAlign * kAlign);
    if (cores <= 0 || tileLimit == 0 || total < 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t requestedCores = std::max<int64_t>(1, std::min(cores, CeilDivLogaddexp(total, kElementsPerCore)));
    const int64_t block = std::max<int64_t>(kAlign, CeilDivLogaddexp(total, requestedCores * kAlign) * kAlign);
    tiling->totalNum = total;
    tiling->blockFactor = block;
    tiling->ubFactor = std::min(block, tileLimit);
    workspace[0] = 0;
    context->SetBlockDim(std::max<int64_t>(1, CeilDivLogaddexp(total, block)));
    context->SetTilingKey(GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LogaddexpCompileInfo {};
IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);
} // namespace optiling
