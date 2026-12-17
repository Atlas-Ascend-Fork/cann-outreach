/*!
 * \file silu_tiling.cpp
 * \brief Silu operator tiling implementation.
 */

#include <algorithm>
#include <cstdint>
#include <vector>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/tiling_api.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint64_t UB_RESERVED_BYTES = 1024U;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "AIV core count is zero"), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "UB size is zero"), return ge::GRAPH_FAILED);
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
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize failed"), return ge::GRAPH_FAILED);

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const int64_t totalNum = inputShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "Input tensor is empty"), return ge::GRAPH_FAILED);

    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType inputDtype = inputDesc->GetDataType();

    uint32_t typeSize = 0;
    if (inputDtype == ge::DT_FLOAT16) {
        typeSize = 2U;
    } else if (inputDtype == ge::DT_FLOAT) {
        typeSize = sizeof(float);
    } else {
        OP_LOGE(context, "Silu only supports float16 and float32");
        return ge::GRAPH_FAILED;
    }

    // Keep GM/UB transfers aligned. The target block size is a tuning knob:
    // fewer/larger blocks can reduce core-startup overhead for this small tensor.
    const uint32_t ubBlockBytes = GetUbBlockSize(context);
    const int64_t alignNum = static_cast<int64_t>(ubBlockBytes / typeSize);
    OP_CHECK_IF(alignNum <= 0, OP_LOGE(context, "Invalid UB block size"), return ge::GRAPH_FAILED);

    const int64_t targetBlockNum = CeilDiv(totalNum, static_cast<int64_t>(SILU_TARGET_BLOCK_ELEMS));
    const int64_t blockNumLimit = (coreNum < targetBlockNum) ? coreNum : targetBlockNum;
    const int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blockNumLimit), alignNum);
    const int64_t blockNum = CeilDiv(totalNum, blockFactor);

    // In the normal path one block handles one tile. In the experimental
    // double-buffer path, each block handles several smaller tiles so MTE and
    // Vector work have a chance to overlap.
    int64_t ubFactor = blockFactor;
    if (SILU_USE_DOUBLE_BUFFER) {
        ubFactor = std::min<int64_t>(blockFactor, static_cast<int64_t>(SILU_TILE_ELEMS));
        ubFactor = CeilAlign(ubFactor, alignNum);
    }

    // Sigmoid is evaluated in FP32 for both input dtypes. Query the temporary
    // buffer requirement for one UB tile of FP32 elements.
    std::vector<int64_t> sigmoidShapeDims = {ubFactor};
    ge::Shape sigmoidShape(sigmoidShapeDims);
    uint32_t maxTmpSize = 0;
    uint32_t minTmpSize = 0;
    AscendC::GetSigmoidMaxMinTmpSize(sigmoidShape, sizeof(float), false, maxTmpSize, minTmpSize);

    // Account for every allocated queue slot and the FP16 FP32 work buffers.
    uint64_t userUbBytes = static_cast<uint64_t>(SILU_BUFFER_NUM) *
        static_cast<uint64_t>(ubFactor) * typeSize * 2U;
    if (inputDtype == ge::DT_FLOAT16) {
        userUbBytes += static_cast<uint64_t>(ubFactor) * sizeof(float) * 2U;
    }

    uint64_t availableTmpBytes = 0;
    if (ubSize > userUbBytes + UB_RESERVED_BYTES) {
        availableTmpBytes = ubSize - userUbBytes - UB_RESERVED_BYTES;
    }
    availableTmpBytes = (availableTmpBytes / ubBlockBytes) * ubBlockBytes;

    OP_CHECK_IF(availableTmpBytes < minTmpSize,
        OP_LOGE(context, "Insufficient UB for Sigmoid temporary buffer"), return ge::GRAPH_FAILED);

    uint32_t tmpBufferSize = maxTmpSize;
    if (tmpBufferSize > availableTmpBytes) {
        tmpBufferSize = static_cast<uint32_t>(availableTmpBytes);
    }

    SiluTilingData* tiling = context->GetTilingData<SiluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = static_cast<uint32_t>(totalNum);
    tiling->blockFactor = static_cast<uint32_t>(blockFactor);
    tiling->ubFactor = static_cast<uint32_t>(ubFactor);
    tiling->tmpBufferSize = tmpBufferSize;

    context->SetBlockDim(static_cast<uint32_t>(blockNum));

    const uint64_t tilingKey = (inputDtype == ge::DT_FLOAT16)
        ? GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling
