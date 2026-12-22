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
#include <algorithm>
#include <limits>
#include "tiling_api.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_BYTES_PER_CORE = 4096;
using SiluConfig::BLOCK_ALIGN_ELEMENTS;
using SiluConfig::VECTOR_ALIGN_BYTES;
using SiluConfig::MAX_TILE_ELEMENTS;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    ubSize = 0; // The platform query returns void; reject an unwritten output.
    coreNum = 0;
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum must be positive"), return ge::GRAPH_FAILED);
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
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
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

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "Silu supports only float32 and float16"), return ge::GRAPH_FAILED);
    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const auto& shape = inputShape->GetStorageShape();
    bool empty = false;
    for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
        const int64_t length = shape.GetDim(dim);
        OP_CHECK_IF(length < 0, OP_LOGE(context, "Invalid input dimension"), return ge::GRAPH_FAILED);
        empty = empty || length == 0;
    }
    int64_t totalNum = empty ? 0 : 1;
    if (!empty) {
        for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
            const int64_t length = shape.GetDim(dim);
            OP_CHECK_IF(totalNum > std::numeric_limits<int64_t>::max() / typeSize / length,
                OP_LOGE(context, "Input shape overflows addressable storage"), return ge::GRAPH_FAILED);
            totalNum *= length;
        }
    }

    int64_t blockDim = 1;
    int64_t blockFactor = BLOCK_ALIGN_ELEMENTS;
    if (totalNum > 0) {
        const int64_t minElements = MIN_BYTES_PER_CORE / typeSize;
        const int64_t usedCores = std::min(coreNum, (totalNum - 1) / minElements + 1);
        const int64_t perCore = (totalNum - 1) / usedCores + 1;
        blockFactor = CeilAlign(perCore, BLOCK_ALIGN_ELEMENTS);
        blockDim = (totalNum - 1) / blockFactor + 1;
    }
    const int64_t vectorElements = VECTOR_ALIGN_BYTES / typeSize;
    const uint64_t bytesPerElement = SiluConfig::BufferBytesPerElement(typeSize);
    int64_t ubFactor = FloorAlign(std::min(blockFactor, MAX_TILE_ELEMENTS), vectorElements);
    // Reserve the library's actual maximum scratch requirement as well as our queues/casts.
    // Sigmoid(float) is used for both dtypes; half is promoted before either arithmetic step.
    for (; ubFactor > 0; ubFactor -= vectorElements) {
        uint32_t maxTmp = std::numeric_limits<uint32_t>::max();
        uint32_t minTmp = std::numeric_limits<uint32_t>::max();
        AscendC::GetSigmoidMaxMinTmpSize(ge::Shape({ubFactor}), sizeof(float), false, maxTmp, minTmp);
        OP_CHECK_IF(maxTmp == std::numeric_limits<uint32_t>::max() ||
                    minTmp == std::numeric_limits<uint32_t>::max() || maxTmp < minTmp,
            OP_LOGE(context, "Invalid Sigmoid scratch-size query"), return ge::GRAPH_FAILED);
        if (static_cast<uint64_t>(ubFactor) * bytesPerElement + maxTmp <= ubSize) {
            break;
        }
    }
    OP_CHECK_IF(ubFactor == 0, OP_LOGE(context, "Insufficient UB for Silu"), return ge::GRAPH_FAILED);

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling
