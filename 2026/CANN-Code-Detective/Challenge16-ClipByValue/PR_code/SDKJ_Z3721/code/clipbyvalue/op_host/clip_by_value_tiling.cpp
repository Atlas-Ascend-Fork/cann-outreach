/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 *
 * 语义：y = max(min(x, clip_value_max), clip_value_min)，三输入同形状逐元素。
 * UB 预算：4 个 dtype 缓冲（x / clip_value_min / clip_value_max / y，单缓冲）
 *          + 1 个 Compare 掩码缓冲（每元素 1 字节）。
 * 对齐：ubFactor / blockFactor 均按 32B 元素数对齐，保证每个 GM 分块起点 32B 对齐；
 *      尾块由 kernel 侧 DataCopyPad 处理（0 填充，只写 currentNum）。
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
constexpr int64_t UB_BLOCK_BYTES = 32;         // UB / GM 对齐粒度（字节）
constexpr int64_t UB_RESERVED_BYTES = 4096;    // 预留 UB 余量，避免多缓冲对齐后越界
constexpr int64_t TENSOR_BUFFER_NUM = 4;       // x / clip_value_min / clip_value_max / y
constexpr int64_t FP32_BUFFER_NUM = 4;         // fp16 走 fp32 中间计算时的额外 fp32 缓冲
constexpr int64_t MASK_BYTES_PER_ELEM = 1;     // Compare 掩码：每元素 1 字节

// 与 op_kernel/clip_by_value.h 的 BytesPerElem 保持一致
static inline int64_t BytesPerElem(int64_t typeSize)
{
    if (typeSize == 2) {
        return TENSOR_BUFFER_NUM * typeSize + FP32_BUFFER_NUM * 4 + MASK_BYTES_PER_ELEM;
    }
    return TENSOR_BUFFER_NUM * typeSize + MASK_BYTES_PER_ELEM;
}

static const gert::Shape g_vec_1_shape = {1};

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
    OP_CHECK_IF(
        (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16),
        OP_LOGE(context, "ClipByValue only supports float32/float16, got dtype %d", static_cast<int32_t>(dtype)),
        return ge::GRAPH_FAILED);

    const int64_t typeSize = (dtype == ge::DT_FLOAT16) ? 2 : 4;
    const int64_t elemPerBlock = UB_BLOCK_BYTES / typeSize;   // 32B 对应元素数

    // 三输入同形状：以 x 的元素数为准，并做一致性校验
    const gert::Shape& xShapeRef = xShape->GetShape();
    int64_t totalNum = (xShapeRef.GetDimNum() == 0) ? 1 : xShapeRef.GetShapeSize();   // 0 维张量按 1 个元素处理
    for (int32_t i = 1; i < 3; ++i) {
        auto inShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
        const gert::Shape& inShapeRef = inShape->GetShape();
        int64_t inNum = (inShapeRef.GetDimNum() == 0) ? 1 : inShapeRef.GetShapeSize();
        OP_CHECK_IF(
            inNum != totalNum,
            OP_LOGE(context, "ClipByValue requires same element count for all inputs, x=%ld input%u=%ld",
                     totalNum, static_cast<uint32_t>(i), inNum),
            return ge::GRAPH_FAILED);
    }

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    int64_t blockFactor = 1;
    int64_t ubFactor = elemPerBlock;
    int64_t blockDim = 1;

    if (totalNum <= 0) {
        // 空张量：给 1 个 block 的空任务（launch 前不 return），kernel 侧直接跳过搬运
        totalNum = 0;
        blockFactor = 0;
        ubFactor = 0;
        blockDim = 1;
    } else {
        // UB 预算：dtype 缓冲（fp16 额外 4 个 fp32 缓冲）+ 1 个 uint8 掩码缓冲
        const int64_t bytesPerElem = BytesPerElem(typeSize);
        int64_t ubAvail = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
        if (ubAvail < bytesPerElem * elemPerBlock) {
            ubAvail = bytesPerElem * elemPerBlock;
        }
        ubFactor = FloorAlign(ubAvail / bytesPerElem, elemPerBlock);
        if (ubFactor <= 0) {
            ubFactor = elemPerBlock;
        }
        if (ubFactor > totalNum) {
            ubFactor = totalNum;
        }

        // 每核按 32B 元素数对齐切分，保证 GM 分块起点对齐
        blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), elemPerBlock);
        if (blockFactor < 1) {
            blockFactor = elemPerBlock;
        }
        blockDim = CeilDiv(totalNum, blockFactor);
        if (blockDim < 1) {
            blockDim = 1;
        }
        if (blockDim > coreNum) {
            blockDim = coreNum;
        }
        // 每核实际只处理 blockFactor 个元素：UB 分块再大也会白占 UB，
        // 挤占框架预留区（LessEqual 第15期实测：不钳制会局部踩踏 WA）。
        if (ubFactor > blockFactor) {
            ubFactor = blockFactor;
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 根据输入 dtype 选择 tilingKey：fp16 -> MODE_0(half)，fp32 -> MODE_1(float)
    uint64_t tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1);
    if (dtype == ge::DT_FLOAT16) {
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
