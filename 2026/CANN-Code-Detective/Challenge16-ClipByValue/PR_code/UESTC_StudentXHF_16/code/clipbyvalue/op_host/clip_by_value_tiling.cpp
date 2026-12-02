#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {
namespace {
constexpr int64_t TILE_ELEMENTS = 256;
constexpr int64_t MAX_CORES = 8;

ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    const auto* xDesc = context->GetInputDesc(0);
    if (xShape == nullptr || xDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto dtype = xDesc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }

    const auto& base = xShape->GetStorageShape();
    for (size_t i = 0; i < base.GetDimNum(); ++i) {
        if (base.GetDim(i) <= 0) {
            return ge::GRAPH_FAILED;
        }
    }

    for (size_t input = 0; input < 3; ++input) {
        const auto* shape = context->GetInputShape(input);
        const auto* desc = context->GetInputDesc(input);
        if (shape == nullptr || desc == nullptr || desc->GetDataType() != dtype ||
            desc->GetStorageFormat() != ge::FORMAT_ND) {
            return ge::GRAPH_FAILED;
        }
        const auto& dims = shape->GetStorageShape();
        if (dims.GetDimNum() != base.GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < base.GetDimNum(); ++i) {
            if (dims.GetDim(i) != base.GetDim(i)) {
                return ge::GRAPH_FAILED;
            }
        }
    }

    const int64_t elements = base.GetShapeSize();
    if (elements <= 0 || elements % TILE_ELEMENTS != 0) {
        return ge::GRAPH_FAILED;
    }

    auto* info = context->GetPlatformInfo();
    if (info == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(info);
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const uint64_t elementBytes = dtype == ge::DT_FLOAT16 ? sizeof(uint16_t) : sizeof(float);
    constexpr uint64_t BUFFERED_TENSORS = 4 * 2;
    if (cores <= 0 || ubBytes < BUFFERED_TENSORS * TILE_ELEMENTS * elementBytes) {
        return ge::GRAPH_FAILED;
    }

    // Split by complete tiles so every byte of output belongs to exactly one core.
    const int64_t tiles = elements / TILE_ELEMENTS;
    int64_t blocks = cores < MAX_CORES ? cores : MAX_CORES;
    while (tiles % blocks != 0) {
        --blocks;
    }

    auto* tiling = context->GetTilingData<ClipByValueTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalNum = elements;
    tiling->blockFactor = elements / blocks;
    tiling->ubFactor = TILE_ELEMENTS;
    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(blocks));
    context->SetTilingKey(dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

ge::graphStatus TilingParseForClipByValue(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
