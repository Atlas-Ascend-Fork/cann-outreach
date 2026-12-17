/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 *
 * 语义：y = max(min(x, clip_value_max), clip_value_min)，三输入同形状逐元素。
 * 切分：按核数均分后把 blockFactor 向上对齐到 32B（8 个 fp32 / 16 个 fp16），使每个核
 *      的分块起点与长度都对齐，kernel 侧可走 DataCopy 对齐搬运；只有总元素数不是对齐
 *      块长整数倍时，末核的尾块才需要 DataCopyPad。
 * UB 预算：4 个缓冲（x / clip_value_min / clip_value_max / y），单缓冲。
 *      ubFactor = min(blockFactor, UB 可容元素数)：每核数据一次搬入搬出；每核只处理
 *      blockFactor 个元素，UB 分块再大也用不上，只会挤占框架预留区。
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
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_BLOCK_BYTES = 32;         // UB / GM 对齐粒度（字节）
constexpr int64_t UB_RESERVED_BYTES = 4096;    // 预留 UB 余量
constexpr int64_t TENSOR_BUFFER_NUM = 4;       // x / clip_value_min / clip_value_max / y

// v11_4core：小张量以固定开销为主，v9 的 8 核（2048/核）已是当前最佳；本变体把
// 每核下限提到 4096（16K 元素 -> 4 核），验证“更少核 = 更少调度开销”是否成立。
// 16 核已实测劣于 8 核，4 核是 8 核下方唯一有意义的档位；其余形状仍按总量自适应。
constexpr int64_t MIN_ELEMS_PER_CORE = 4096;
constexpr int64_t MAX_BLOCK_DIM = 16;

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

    auto xDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    auto xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const ge::DataType dtype = xDesc->GetDataType();

    // 三输入同形状：以 x 的元素数为准，并校验 clip_value_min / clip_value_max 元素数一致
    int64_t totalNum = EnsureNotScalar(xShape->GetShape()).GetShapeSize();
    for (int32_t i = 1; i < 3; ++i) {
        auto inShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
        OP_CHECK_IF(
            EnsureNotScalar(inShape->GetShape()).GetShapeSize() != totalNum,
            OP_LOGE(context, "ClipByValue requires same element count for all inputs"),
            return ge::GRAPH_FAILED);
    }

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const bool isFp16 = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16);
    const int64_t typeSize = isFp16 ? 2 : 4;
    const int64_t elemPerBlock = UB_BLOCK_BYTES / typeSize;   // 32B 对应的元素数

    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    int64_t blockDim = 1;

    OP_CHECK_IF(
        totalNum < 0, OP_LOGE(context, "ClipByValue: negative element count is invalid"), return ge::GRAPH_FAILED);

    if (totalNum == 0) {
        // 空张量：下发 1 个 block 的空任务，kernel 侧直接跳过搬运。
        // blockFactor=0 表示不处理元素；ubFactor 不能为 0（kernel 会把它当循环步长/除数）。
        blockFactor = 0;
        ubFactor = elemPerBlock;
    } else {
        // 按总量自适应启核：每核至少 MIN_ELEMS_PER_CORE 个元素，至多 MAX_BLOCK_DIM 核
        int64_t blocks = CeilDiv(totalNum, MIN_ELEMS_PER_CORE);
        if (blocks < 1) {
            blocks = 1;
        }
        if (blocks > coreNum) {
            blocks = coreNum;
        }
        if (blocks > MAX_BLOCK_DIM) {
            blocks = MAX_BLOCK_DIM;
        }

        // 每核分块向上对齐到 32B，保证分块起点对齐、可走 DataCopy 对齐搬运
        blockFactor = CeilAlign(CeilDiv(totalNum, blocks), elemPerBlock);
        blockDim = CeilDiv(totalNum, blockFactor);
        if (blockDim < 1) {
            blockDim = 1;
        }
        if (blockDim > blocks) {
            blockDim = blocks;
        }

        // 单缓冲：4 个缓冲各放 blockFactor 个元素即可一次搬入搬出
        int64_t ubAvail = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
        int64_t ubCap = FloorAlign(ubAvail / (TENSOR_BUFFER_NUM * typeSize), elemPerBlock);
        if (ubCap < elemPerBlock) {
            ubCap = elemPerBlock;
        }
        ubFactor = (blockFactor < ubCap) ? blockFactor : ubCap;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 根据输入 dtype 选择 tilingKey：fp16 -> MODE_0(half)，fp32 -> MODE_1(float)
    uint64_t tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1);
    if (isFp16) {
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0);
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
