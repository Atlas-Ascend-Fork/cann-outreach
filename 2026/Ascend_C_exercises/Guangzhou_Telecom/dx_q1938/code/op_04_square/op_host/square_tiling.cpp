/*!
 * \file square_tiling.cpp
 * \brief Square 算子 Tiling 实现（竞速优化版）
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/square_tiling_data.h"
#include "../op_kernel/square_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE_FP32 = 4;
constexpr int64_t TYPE_SIZE_FP16 = 2;
// 单缓冲：输入 1 份 + 输出 1 份
constexpr int64_t UB_BUFFER_NUM = 2;
// DataCopyPad 使用 DataCopyParams 时 blockLen 为 uint16，留 32B 余量
constexpr int64_t MAX_COPY_BYTES = 65504;
constexpr int64_t DEFAULT_UB_BLOCK_SIZE = 32;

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

static ge::graphStatus SquareTilingFunc(gert::TilingContext* context)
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

    SquareTilingData* tiling = context->GetTilingData<SquareTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* inputStorageShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStorageShapePtr);
    const gert::Shape inputShape = EnsureNotScalar(inputStorageShapePtr->GetOriginShape());
    const int64_t totalNum = static_cast<int64_t>(inputShape.GetShapeSize());

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT16 && dataType != ge::DT_FLOAT,
        OP_LOGE(context, "Square: unsupported dtype %d, only float16/float32 are supported",
                static_cast<int32_t>(dataType)),
        return ge::GRAPH_FAILED);

    const uint64_t tilingKey = (dataType == ge::DT_FLOAT16) ?
        GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);

    if (totalNum <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    const int64_t typeSize = (dataType == ge::DT_FLOAT16) ? TYPE_SIZE_FP16 : TYPE_SIZE_FP32;
    int64_t ubBlockSize = static_cast<int64_t>(GetUbBlockSize(context));
    if (ubBlockSize <= 0) {
        ubBlockSize = DEFAULT_UB_BLOCK_SIZE;
    }
    // 32B 对齐对应的元素数（fp32: 8，fp16: 16）
    int64_t alignNum = ubBlockSize / typeSize;
    if (alignNum < 1) {
        alignNum = 1;
    }

    // 核数按数据量分档：小 shape 少开核，降低多核启动开销
    int64_t targetCoreNum = coreNum;
    if (totalNum <= 2048) {
        targetCoreNum = 1;
    } else if (totalNum <= 8192) {
        targetCoreNum = (coreNum < 4) ? coreNum : 4;
    } else if (totalNum <= 32768) {
        targetCoreNum = (coreNum < 8) ? coreNum : 8;
    } else if (totalNum <= 131072) {
        targetCoreNum = (coreNum < 16) ? coreNum : 16;
    }

    // 每核元素数：按 32B 对齐，保证绝大部分 GM 地址/长度命中 DataCopy 快路径
    int64_t blockFactor = CeilDiv(totalNum, targetCoreNum);
    blockFactor = CeilAlign(blockFactor, alignNum);
    if (blockFactor < alignNum) {
        blockFactor = alignNum;
    }

    int64_t blockDim = CeilDiv(totalNum, blockFactor);
    if (blockDim < 1) {
        blockDim = 1;
    }
    if (blockDim > coreNum) {
        blockDim = coreNum;
    }
    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 单缓冲下 UB 分两份（输入 + 输出），并限制单次搬运字节数
    int64_t perBufferBytes = FloorAlign(static_cast<int64_t>(ubSize) / UB_BUFFER_NUM, ubBlockSize);
    if (perBufferBytes > MAX_COPY_BYTES) {
        perBufferBytes = MAX_COPY_BYTES;
    }
    int64_t ubFactor = perBufferBytes / typeSize;

    // 单核一次只需要 blockFactor 个元素，且不超过它
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }
    if (ubFactor <= 0) {
        ubFactor = alignNum;
    }
    ubFactor = FloorAlign(ubFactor, alignNum);
    if (ubFactor <= 0) {
        ubFactor = alignNum;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    OP_LOGD(context, "Square tiling: totalNum=%ld, blockFactor=%ld, ubFactor=%ld, blockDim=%ld",
            tiling->totalNum, tiling->blockFactor, tiling->ubFactor, blockDim);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSquare([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SquareCompileInfo {};

IMPL_OP_OPTILING(Square).Tiling(SquareTilingFunc).TilingParse<SquareCompileInfo>(TilingParseForSquare);

} // namespace optiling
