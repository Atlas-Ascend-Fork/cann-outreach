#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {
using NsClipByValue::kElements;

static bool ValidShape(const gert::StorageShape* shape)
{
    if (!shape) return false;
    const auto& s = shape->GetStorageShape();
    return s.GetDimNum() == 2 && s.GetDim(0) == 8 && s.GetDim(1) == 2048;
}

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* ctx)
{
    auto platformInfo = ctx->GetPlatformInfo();
    auto x = ctx->GetInputDesc(0);
    if (!platformInfo || !x) return ge::GRAPH_FAILED;
    const auto dtype = x->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 3; ++i) {
        auto desc = ctx->GetInputDesc(i);
        if (!desc || desc->GetDataType() != dtype || !ValidShape(ctx->GetInputShape(i)))
            return ge::GRAPH_FAILED;
    }
    auto y = ctx->GetOutputDesc(0);
    if (!y || y->GetDataType() != dtype || !ValidShape(ctx->GetOutputShape(0)))
        return ge::GRAPH_FAILED;
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    int64_t cores = std::min<int64_t>(dtype == ge::DT_FLOAT16 ? 4 : 8, platform.GetCoreNumAiv());
    if (cores <= 0 || ub < 4 * 256) return ge::GRAPH_FAILED;
    int64_t bytes = dtype == ge::DT_FLOAT ? 4 : 2;
    int64_t lanes = 256 / bytes;
    int64_t block = ((kElements + cores * lanes - 1) / (cores * lanes)) * lanes;
    int64_t tile = std::min<int64_t>(block, ub / (4 * 256) * lanes);
    auto plan = ctx->GetTilingData<ClipByValueTilingData>();
    auto workspace = ctx->GetWorkspaceSizes(1);
    if (!plan || !workspace) return ge::GRAPH_FAILED;
    plan->totalNum = kElements;
    plan->blockFactor = block;
    plan->ubFactor = tile;
    workspace[0] = 0;
    const int64_t blockDim = (kElements + block - 1) / block;
    ctx->SetBlockDim(blockDim);
    const bool isHalf = dtype == ge::DT_FLOAT16;
    const int64_t fixedLength = isHalf ? NsClipByValue::kFixedHalfLength : NsClipByValue::kFixedFloatLength;
    if (tile == fixedLength && block == fixedLength && blockDim * fixedLength == kElements) {
        ctx->SetTilingKey(isHalf ? GET_TPL_TILING_KEY(CLIPBYVALUE_FIXED_HALF)
                                 : GET_TPL_TILING_KEY(CLIPBYVALUE_FIXED_FLOAT));
    } else {
        ctx->SetTilingKey(isHalf ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0)
                                 : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
    }
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(Parse);
}
