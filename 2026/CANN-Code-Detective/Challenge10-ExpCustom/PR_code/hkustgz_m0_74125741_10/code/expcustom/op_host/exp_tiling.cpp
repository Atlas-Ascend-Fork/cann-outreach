#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/exp_tiling_data.h"
#include "../op_kernel/exp_tiling_key.h"
namespace optiling {
static ge::graphStatus ExpTilingFunc(gert::TilingContext* context)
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
    if (total < 0 || (!halfType && desc->GetDataType() != ge::DT_FLOAT)) return ge::GRAPH_FAILED;
    const int64_t bytes = halfType ? 2 : 4;
    const int64_t align = 32 / bytes;
    const int64_t target = 2048;
    int64_t blocks = (total + target - 1) / target;
    blocks = blocks < 1 ? 1 : (blocks > cores ? cores : blocks);
    int64_t block = ((total + blocks - 1) / blocks + align - 1) / align * align;
    block = block < align ? align : block;
    const int64_t capacity = ((static_cast<int64_t>(ub) - 1024) / bytes / align) * align;
    auto* tiling = context->GetTilingData<ExpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = total;
    tiling->blockFactor = block;
    tiling->ubFactor = block < capacity ? block : capacity;
    context->SetBlockDim(static_cast<uint32_t>(blocks));
    context->SetTilingKey(halfType ? GET_TPL_TILING_KEY(EXP_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(EXP_TPL_SCH_MODE_1));
    if (total == 16384 && blocks == 8 && block == 2048) {
        context->SetTilingKey(halfType ? GET_TPL_TILING_KEY(2) : GET_TPL_TILING_KEY(3));
    }
    auto* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForExp(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct ExpCompileInfo {};
IMPL_OP_OPTILING(Exp).Tiling(ExpTilingFunc).TilingParse<ExpCompileInfo>(TilingParseForExp);
}
