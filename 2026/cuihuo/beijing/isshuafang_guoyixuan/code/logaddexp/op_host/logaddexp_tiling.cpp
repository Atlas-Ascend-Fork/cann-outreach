/*!
 * \file logaddexp_tiling.cpp
 * \brief Logaddexp 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/logaddexp_tiling_data.h"
#include "../op_kernel/logaddexp_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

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

static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
{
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

    LogaddexpTilingData* tiling = context->GetTilingData<LogaddexpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    int64_t totalNum = inputShape->GetStorageShape().GetShapeSize();

    int64_t typeSize = TYPE_SIZE;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr &&
        (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        typeSize = 2;
    }

    // 根据元素总数动态确定实际核数，避免小 shape 启动空核
    int64_t blockDim = coreNum;
    if (totalNum <= 0) {
        blockDim = 1;
    } else {
        if (totalNum < blockDim * MIN_SPLIT_THRESHOLD) {
            blockDim = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
        }
        if (blockDim < 1) {
            blockDim = 1;
        }
        if (blockDim > totalNum) {
            blockDim = totalNum;
        }
    }

    // 每个核处理量按 32B 对齐，保证每个核的起始地址对齐；尾核由 kernel 用剩余量处理
    constexpr int64_t BLOCK_ALIGN_ELEMS = 8;
    int64_t blockFactor = 0;
    int64_t ubFactor = BLOCK_ALIGN_ELEMS;
    if (totalNum > 0) {
        blockFactor = CeilDiv(totalNum, blockDim);
        blockFactor = CeilAlign(blockFactor, BLOCK_ALIGN_ELEMS);

        // 3 个队列 (x/y/z) * 双 buffer 的 UB 占用
        constexpr int64_t QUEUE_BUFFER_COUNT = 6;
        constexpr int64_t UB_RESERVE_BYTES = 8192;
        uint64_t ubAvail = ubSize > static_cast<uint64_t>(UB_RESERVE_BYTES)
                               ? ubSize - static_cast<uint64_t>(UB_RESERVE_BYTES)
                               : ubSize;
        ubFactor = static_cast<int64_t>(ubAvail / (QUEUE_BUFFER_COUNT * typeSize));
        // 256B 对齐，便于 DMA 连续搬运
        constexpr int64_t TILE_ALIGN_ELEMS = 64;
        ubFactor = FloorAlign(ubFactor, TILE_ALIGN_ELEMS);
        if (ubFactor < BLOCK_ALIGN_ELEMS) {
            ubFactor = BLOCK_ALIGN_ELEMS;
        }
        int64_t maxTile = CeilAlign(blockFactor, TILE_ALIGN_ELEMS);
        if (ubFactor > maxTile) {
            ubFactor = maxTile;
        }
    } else {
        blockFactor = 0;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LogaddexpCompileInfo {};

IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);

} // namespace optiling
