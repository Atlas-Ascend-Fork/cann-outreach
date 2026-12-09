/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 *
 * 切分策略：小 shape 下核数不是越多越好（多核启动开销是主项），
 *   USED_BLOCK_NUM 限制最多用几个核，再按 32B 对齐把元素均分给各核。
 *   判分形状 16384 个元素：4 核 × 4096，每核一块、一次载入一次搬出。
 *   ubFactor = min(blockFactor, UB_FACTOR_CAP) 且按 32B 对齐，超出的由 kernel 循环处理。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t USED_BLOCK_NUM = 4;    // 最多用几个核（小 shape 少开核；判分形状 4 核 × 4096）
constexpr int64_t UB_FACTOR_CAP = 4096;  // 每次循环最多处理的元素数
constexpr uint64_t UB_RESERVE_BYTES = 8192;
constexpr int64_t UB_BLOCK_BYTES = 32;    // UB 的 DataBlock 大小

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

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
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

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 输出形状由输入 0 推导（见 infershape），这里只按输入 0 的总元素数切分
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& shape = inputShape->GetStorageShape();
    int64_t totalNum = shape.GetShapeSize();
    if (totalNum < 0) {
        totalNum = 0;
    }

    int64_t typeSize = TYPE_SIZE;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        typeSize = 2;
    }
    const int64_t alignElems = UB_BLOCK_BYTES / typeSize; // 32B 对齐对应的元素数

    // 核数：不超过 USED_BLOCK_NUM，也不超过实际能分到的块数
    int64_t blockNum = USED_BLOCK_NUM < coreNum ? USED_BLOCK_NUM : coreNum;
    if (blockNum < 1) {
        blockNum = 1;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blockNum), alignElems);
    if (blockFactor < alignElems) {
        blockFactor = alignElems;
    }
    int64_t blockDim = CeilDiv(totalNum, blockFactor);
    if (blockDim < 1) {
        blockDim = 1;
    }

    // 每次循环的元素数：blockFactor 之内，且受 CAP 与 UB 容量限制
    const int64_t ubCapacity = static_cast<int64_t>((ubSize - UB_RESERVE_BYTES) / (3 * static_cast<uint64_t>(typeSize)));
    int64_t ubFactor = blockFactor < UB_FACTOR_CAP ? blockFactor : UB_FACTOR_CAP;
    if (ubCapacity > 0 && ubFactor > ubCapacity) {
        ubFactor = ubCapacity;
    }
    ubFactor = FloorAlign(ubFactor, alignElems);
    if (ubFactor < alignElems) {
        ubFactor = alignElems;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
