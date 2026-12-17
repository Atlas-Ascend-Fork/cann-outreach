#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (coreNum <= 0 || ubSize == 0) {
        return ge::GRAPH_FAILED;
    }

    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = 0;

    auto inputDesc = context->GetInputDesc(0);
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    SiluTilingData* tiling = context->GetTilingData<SiluTilingData>();
    if (inputDesc == nullptr || inputShape == nullptr || tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    ge::DataType dtype = inputDesc->GetDataType();
    bool isHalf = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16);
    int64_t typeSize = isHalf ? 2 : 4;
    int64_t blockAlign = 32 / typeSize;
    int64_t vecAlign = 256 / typeSize;

    const auto& shape = inputShape->GetStorageShape();
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        totalNum *= shape.GetDim(i);
    }

    uint64_t tilingKey = isHalf
        ? GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);

    if (totalNum <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->ubFactor = blockAlign;
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), vecAlign);
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);

    int64_t maxUbElems = FloorAlign(static_cast<int64_t>(ubSize) / (8 * typeSize), vecAlign);
    if (maxUbElems < blockAlign) {
        maxUbElems = blockAlign;
    }
    int64_t ubFactor = std::min(blockFactor, maxUbElems);

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling