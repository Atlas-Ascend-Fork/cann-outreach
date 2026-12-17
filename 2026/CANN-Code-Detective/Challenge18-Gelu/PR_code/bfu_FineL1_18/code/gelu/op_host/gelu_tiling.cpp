/*!
 * \file gelu_tiling.cpp
 * \brief Gelu 分核与 UB 切分
 */
#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

namespace optiling {
namespace {
using Ops::Base::CeilDiv;
constexpr int64_t BLOCK_ALIGN = 256; // FP16 / FP32 的核间起始偏移均为 512 B 的倍数。
} // namespace

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* shape = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    const auto dtype = desc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "Gelu supports only float32 and float16"), return ge::GRAPH_FAILED);
    const int64_t total = shape->GetStorageShape().GetShapeSize();
    const int64_t cores = platform_ascendc::PlatformAscendC(platformInfo).GetCoreNumAiv();
    OP_CHECK_IF(total < 0 || cores == 0, OP_LOGE(context, "Invalid shape or AIV count"), return ge::GRAPH_FAILED);

    auto* tiling = context->GetTilingData<GeluTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;
    tiling->totalNum = total;

    // 每核恰好一个完整 tile 时，用模板参数消去设备侧 tiling 读取、循环和尾块判断。
    constexpr int64_t tile = NsGelu::SINGLE_TILE;
    const bool single = total > 0 && total % tile == 0 && total / tile <= cores;
    const bool fp16 = dtype == ge::DT_FLOAT16;
    uint32_t mode;
    if (single) {
        tiling->blockFactor = tile;
        tiling->ubFactor = tile;
        context->SetBlockDim(static_cast<uint32_t>(total / tile));
        mode = fp16 ? GELU_FP16_SINGLE : GELU_FP32_SINGLE;
    } else {
        // 按对齐单元分核，空张量仅启动一个不访存的核。
        const int64_t units = CeilDiv(std::max<int64_t>(total, 1), BLOCK_ALIGN);
        const int64_t unitsPerCore = CeilDiv(units, cores);
        tiling->blockFactor = unitsPerCore * BLOCK_ALIGN;
        tiling->ubFactor = std::min<int64_t>(tiling->blockFactor, NsGelu::MAX_TILE);
        context->SetBlockDim(static_cast<uint32_t>(CeilDiv(units, unitsPerCore)));
        mode = fp16 ? GELU_FP16 : GELU_FP32;
    }
    context->SetTilingKey(GET_TPL_TILING_KEY(mode));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);

} // namespace optiling
