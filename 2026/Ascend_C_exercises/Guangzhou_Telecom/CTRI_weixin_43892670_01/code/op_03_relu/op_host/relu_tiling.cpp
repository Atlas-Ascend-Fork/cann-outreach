/*!
 * \file relu_tiling.cpp
 * \brief Relu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/relu_tiling_data.h"
#include "../op_kernel/relu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_BYTES = 4096;       // 每核至少处理 4KB，摊薄每核固定开销
constexpr int64_t ELEM_ALIGN_FACTOR = 512;      // 多核切分时元素对齐因子
constexpr int64_t ALIGN_256 = 256;              // UB 切分按 256B 对齐
constexpr int64_t BUFFER_NUM = 2;               // Double Buffer
constexpr int64_t REPEAT_BYTES = 256;           // 单次 Vector repeat 的字节数
constexpr int64_t MAX_REPEAT = 255;             // repeatTimes 上限

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

// CANN 9.0.0 中 TilingContext::GetInputShape() 返回 const gert::StorageShape*，
// 而 StorageShape 不能隐式转换为 const Shape&，必须先解包 GetStorageShape()。
static inline const gert::Shape EnsureNotScalar(const gert::StorageShape& in_shape) {
    return EnsureNotScalar(in_shape.GetStorageShape());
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

static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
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

    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 输入 shape 展平成一维元素总数（标量按 1 个元素处理）
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape inputShape = EnsureNotScalar(*inputShapePtr);
    int64_t totalNum = inputShape.GetShapeSize();
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "totalNum is invalid: %ld", totalNum), return ge::GRAPH_FAILED);

    // 根据输入 dtype 选择 tilingKey，并确定元素字节数
    uint64_t tilingKey;
    int64_t typeSize;
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    if (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_0);
        typeSize = 2;
    } else {
        tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_1);
        typeSize = 4;
    }

    // 1. 多核切分：按字节门限先收敛核数（小 shape 避免过度分核），blockFactor 按 512 元素对齐。
    //    512 元素对齐同时保证每核 GM 起始偏移满足 DMA 32B 对齐，主体 tile 可走无 pad 快路径。
    int64_t usedCoreNum = CeilDiv(totalNum * typeSize, MIN_SPLIT_BYTES);
    usedCoreNum = usedCoreNum < coreNum ? usedCoreNum : coreNum;
    usedCoreNum = usedCoreNum < 1 ? 1 : usedCoreNum;
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), ELEM_ALIGN_FACTOR);
    int64_t blockNum = CeilDiv(totalNum, blockFactor);
    blockNum = blockNum < 1 ? 1 : blockNum;

    // 2. UB 切分：输入/输出各 BUFFER_NUM 份（双缓冲），单次处理量按 256B 对齐，
    //    让 4 份 buffer 尽可能占满 UB（UB 利用率接近 100%）。
    //    同时不超过 Maxs 单次调用的 calCount 上限（255 repeat），保证一次 Vector 指令算完一个 tile。
    int64_t alignFactor = ALIGN_256 / typeSize;
    int64_t maxCalCount = MAX_REPEAT * (REPEAT_BYTES / typeSize);
    int64_t maxElemNum = static_cast<int64_t>(ubSize) / (2 * typeSize * BUFFER_NUM);
    int64_t ubFactor = FloorAlign(maxElemNum, alignFactor);
    ubFactor = ubFactor < alignFactor ? alignFactor : ubFactor;
    ubFactor = ubFactor > maxCalCount ? maxCalCount : ubFactor;
    ubFactor = ubFactor > blockFactor ? blockFactor : ubFactor;

    // 3. 写入 tiling 并下发核数
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->SetBlockDim(blockNum);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ReluCompileInfo {};

IMPL_OP_OPTILING(Relu).Tiling(ReluTilingFunc).TilingParse<ReluCompileInfo>(TilingParseForRelu);

} // namespace optiling