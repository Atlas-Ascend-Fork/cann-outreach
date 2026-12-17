/*!
 * \file silu_tiling.cpp
 * \brief Silu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MAX_BLOCKS = 32;
constexpr int64_t MAX_TILE = 1024;
constexpr int64_t ALIGN_BYTES = 32;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
{
    const auto* input = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    const auto& shape = input->GetStorageShape();
    if (shape.GetDimNum() != 2 || shape.GetDim(0) != 8 || shape.GetDim(1) != 2048) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = desc->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    const bool isHalf = dtype == ge::DT_FLOAT16;
    const int64_t elementBytes = isHalf ? 2 : 4;
    const int64_t elements = shape.GetDim(0) * shape.GetDim(1);
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    SiluTilingData* tiling = context->GetTilingData<SiluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // A power-of-two block count divides the supported tensor without an unaligned tail.
    int64_t blocks = 1;
    while (blocks * 2 <= coreNum && blocks < MAX_BLOCKS) {
        blocks *= 2;
    }
    const int64_t blockLength = elements / blocks;
    const int64_t alignment = ALIGN_BYTES / elementBytes;
    // Use at most one quarter of UB for the four queued slots.
    const int64_t capacity = static_cast<int64_t>(ubSize / (16 * elementBytes));
    int64_t tileLength = blockLength < MAX_TILE ? blockLength : MAX_TILE;
    if (tileLength > capacity) {
        tileLength = (capacity / alignment) * alignment;
    }
    // DataCopy requires 32-byte aligned offsets and lengths, including the final tile.
    if (tileLength == 0 || elements % blocks != 0 || blockLength % alignment != 0 ||
        tileLength % alignment != 0) {
        OP_LOGE(context, "Invalid tiling for 32-byte aligned DataCopy");
        return ge::GRAPH_FAILED;
    }
    tiling->totalNum = elements;
    tiling->blockFactor = blockLength;
    tiling->ubFactor = tileLength;
    context->SetBlockDim(blocks);
    context->SetTilingKey(isHalf ? GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0) :
        GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling
