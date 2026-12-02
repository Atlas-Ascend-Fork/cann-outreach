#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/sqrt_tiling_data.h"
#include "../op_kernel/sqrt_tiling_key.h"
namespace optiling {
static ge::graphStatus SqrtTilingFunc(gert::TilingContext* context)
{
    auto* info = context->GetPlatformInfo();
    const auto* shape = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, info);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    auto platform = platform_ascendc::PlatformAscendC(info);
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    if (cores < 1 || ub < 2048) return ge::GRAPH_FAILED;
    const int64_t total = shape->GetStorageShape().GetShapeSize();
    const bool halfType = desc->GetDataType() == ge::DT_FLOAT16;
    if (total <= 0 || (!halfType && desc->GetDataType() != ge::DT_FLOAT)) return ge::GRAPH_FAILED;
    const int64_t bytes = halfType ? 2 : 4;
    const int64_t align = 32 / bytes;
    constexpr int64_t fixedCores = 8;
    const int64_t target = 16384 / fixedCores;
    int64_t blocks = (total - 1) / target + 1;
    const int64_t coreLimit = total * bytes >= 262144 && cores > 32 ? 32 : cores;
    blocks = blocks > coreLimit ? coreLimit : blocks;
    int64_t block = (((total - 1) / blocks + 1) + align - 1) / align * align;
    block = block < align ? align : block;
    const int64_t capacity = ((static_cast<int64_t>(ub) - 1024) / (4 * bytes) / align) * align;
    const int64_t pipelineTile = (halfType ? 32768 : 24576) / bytes;
    auto* tiling = context->GetTilingData<SqrtTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = total;
    tiling->blockFactor = block;
    const int64_t tile = capacity < pipelineTile ? capacity : pipelineTile;
    tiling->ubFactor = block < tile ? block : tile;
    context->SetBlockDim(static_cast<uint32_t>(blocks));
    context->SetTilingKey(halfType ? GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_1));
    if (total == 16384 && blocks == fixedCores && block == target &&
        capacity >= target) {
        context->SetTilingKey(halfType ? GET_TPL_TILING_KEY(2) : GET_TPL_TILING_KEY(3));
    }
    if (block == total / blocks && total % blocks == 0 && ub >= 6 * 24576 + 256) {
        switch (block * bytes) {
            case 131072:
                context->SetTilingKey(halfType ? GET_TPL_TILING_KEY(8) : GET_TPL_TILING_KEY(9));
                break;
            case 262144:
                context->SetTilingKey(halfType ? GET_TPL_TILING_KEY(10) : GET_TPL_TILING_KEY(11));
                break;
            default:
                break;
        }
    }
    auto* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForSqrt(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct SqrtCompileInfo {};
IMPL_OP_OPTILING(Sqrt).Tiling(SqrtTilingFunc).TilingParse<SqrtCompileInfo>(TilingParseForSqrt);
}
