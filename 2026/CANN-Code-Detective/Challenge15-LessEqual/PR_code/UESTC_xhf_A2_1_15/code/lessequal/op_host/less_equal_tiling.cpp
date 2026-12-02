#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {
namespace {
constexpr int64_t kRows = 8;
constexpr int64_t kColumns = 2048;
constexpr int64_t kElements = kRows * kColumns;
constexpr int64_t kElementsPerMaskBlock = 256; // 32 bytes of packed comparison bits.
constexpr int64_t kMinElementsPerCore = 1024;
constexpr int64_t kMaxTileElements = 256;

bool IsChallengeShape(const gert::StorageShape* shape)
{
    if (shape == nullptr) {
        return false;
    }
    const auto& storage = shape->GetStorageShape();
    return storage.GetDimNum() == 2 && storage.GetDim(0) == kRows && storage.GetDim(1) == kColumns;
}
} // namespace

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t availableCores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    OP_CHECK_IF(availableCores <= 0, OP_LOGE(context, "No AIV core available"), return ge::GRAPH_FAILED);

    const auto* x1 = context->GetInputDesc(0);
    const auto* x2 = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2);
    const auto dtype = x1->GetDataType();
    OP_CHECK_IF((dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) || x2->GetDataType() != dtype,
        OP_LOGE(context, "LessEqual requires two inputs of the same float16 or float32 type"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsChallengeShape(context->GetInputShape(0)) || !IsChallengeShape(context->GetInputShape(1)),
        OP_LOGE(context, "LessEqual challenge inputs must have shape (8, 2048)"), return ge::GRAPH_FAILED);

    int64_t cores = std::min(availableCores, kElements / kMinElementsPerCore);
    const int64_t maskBlocks = kElements / kElementsPerMaskBlock;
    while (maskBlocks % cores != 0) {
        --cores;
    }
    const int64_t blockElements = kElements / cores;
    const uint64_t inputBytes = dtype == ge::DT_FLOAT16 ? 2 : 4;
    // Two input queues and one byte-output queue are double buffered.
    // Three half tensors hold 1, 0 and selected values, with one packed mask.
    const uint64_t bytesPerMaskBlock = kElementsPerMaskBlock * (4 * inputBytes + 2 + 3 * 2) + 32;
    const int64_t maxMaskBlocks = std::min<uint64_t>(ubBytes / bytesPerMaskBlock,
                                                     kMaxTileElements / kElementsPerMaskBlock);
    OP_CHECK_IF(maxMaskBlocks == 0, OP_LOGE(context, "Insufficient vector UB space"), return ge::GRAPH_FAILED);
    const int64_t tileElements = std::min(blockElements, maxMaskBlocks * kElementsPerMaskBlock);

    auto* data = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    data->totalNum = kElements;
    data->blockFactor = blockElements;
    data->ubFactor = tileElements;
    context->GetRawTilingData()->SetDataSize(sizeof(LessEqualTilingData));
    context->SetBlockDim(static_cast<uint32_t>(cores));
    if (dtype == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0));
    } else {
        context->SetTilingKey(GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1));
    }
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};
static ge::graphStatus TilingParseForLessEqual(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);
} // namespace optiling
