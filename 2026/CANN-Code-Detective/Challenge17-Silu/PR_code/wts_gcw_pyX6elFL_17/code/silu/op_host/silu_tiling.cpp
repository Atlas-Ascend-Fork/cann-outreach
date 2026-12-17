/*!
 * \file silu_tiling.cpp
 * \brief Silu 算子 Tiling 实现
 */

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

constexpr int64_t DMA_BLOCK_BYTES = 32;
constexpr int64_t TARGET_BLOCK_ELEMENTS = 1024;
constexpr int64_t MAX_TILE_ELEMENTS = 512;
constexpr int64_t QUEUE_SLOTS = 4;

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
{
    const auto* inputShape = context->GetInputShape(0);
    const auto* inputDesc = context->GetInputDesc(0);
    auto* platform = context->GetPlatformInfo();
    auto* tiling = context->GetTilingData<SiluTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, platform);
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);

    const auto dtype = inputDesc->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    const bool isHalf = dtype == ge::DT_FLOAT16;
    const int64_t elementBytes = isHalf ? 2 : 4;
    const int64_t alignment = DMA_BLOCK_BYTES / elementBytes;
    const auto& shape = inputShape->GetStorageShape();
    const int64_t totalNum = shape.GetDimNum() == 0 ? 1 : shape.GetShapeSize();
    if (totalNum < 0) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platform);
    const int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    // 将一半 UB 留给 Sigmoid 的内部工作区。输入和输出各占两个队列槽。
    const int64_t queueElements = static_cast<int64_t>(ubSize / 2 / QUEUE_SLOTS / elementBytes);
    const int64_t tileLimit = FloorAlign(queueElements, alignment);
    if (coreNum <= 0 || tileLimit <= 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t workElements = std::max<int64_t>(totalNum, 1);
    const int64_t targetCores = std::min<int64_t>(coreNum, CeilDiv(workElements, TARGET_BLOCK_ELEMENTS));
    const int64_t blockFactor = CeilAlign(CeilDiv(workElements, targetCores), alignment);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = std::min({blockFactor, tileLimit, MAX_TILE_ELEMENTS});

    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(CeilDiv(workElements, blockFactor)));
    const uint32_t schMode = isHalf ? SILU_TPL_SCH_MODE_0 : SILU_TPL_SCH_MODE_1;
    ASCENDC_TPL_SEL_PARAM(context, schMode);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling
