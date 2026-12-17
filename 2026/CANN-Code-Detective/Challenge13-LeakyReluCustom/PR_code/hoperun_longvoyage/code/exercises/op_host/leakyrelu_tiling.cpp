/*!
 * \file leakyrelu_tiling.cpp
 * \brief Leakyrelu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t ALIGN_BYTES = 32;              // UB 上 DataCopy 的对齐字节数
constexpr int64_t BUFFER_NUM = 2;                // 与 kernel 侧双缓冲保持一致
constexpr float DEFAULT_NEGATIVE_SLOPE = 0.01f;  // 属性缺省值
// 单核期望搬运的最小字节数：小 shape 下核数越多，多核调度/搬运启动开销占比越大，
// 因此按数据量收敛实际核数；数据量大时才逐步打满 coreNum
constexpr int64_t TARGET_BYTES_PER_CORE = 8 * 1024;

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

static ge::graphStatus GetTotalNum(gert::TilingContext* context, int64_t& totalNum)
{
    totalNum = 0;
    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const gert::Shape& shape = EnsureNotScalar(xShape->GetStorageShape());
    totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        totalNum *= shape.GetDim(i);
    }
    return ge::GRAPH_SUCCESS;
}

static float GetNegativeSlope(gert::TilingContext* context)
{
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return DEFAULT_NEGATIVE_SLOPE;
    }
    const float* slopePtr = attrs->GetAttrPointer<float>(0);
    if (slopePtr == nullptr) {
        return DEFAULT_NEGATIVE_SLOPE;
    }
    return *slopePtr;
}

static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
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

    LeakyreluTilingData* tiling = context->GetTilingData<LeakyreluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    const bool isFp16 = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16);
    const int64_t typeSize = isFp16 ? 2 : 4;
    const int64_t alignNum = ALIGN_BYTES / typeSize;  // 单次搬运的对齐元素个数

    int64_t totalNum = 0;
    OP_CHECK_IF(
        GetTotalNum(context, totalNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetTotalNum error"),
        return ge::GRAPH_FAILED);

    // 每个元素占用的 UB：输入、输出各 BUFFER_NUM 块；
    // fp16/bf16 额外用两块 float 缓冲做升精度计算，保证与 float32 参考精度一致
    const int64_t ubBytesPerElem =
        BUFFER_NUM * 2 * typeSize + (isFp16 ? 2 * static_cast<int64_t>(sizeof(float)) : 0);

    int64_t blockFactor = 1;
    int64_t ubFactor = alignNum;
    int64_t usedCoreNum = 1;
    if (totalNum > 0) {
        // 先按“每核至少搬运 TARGET_BYTES_PER_CORE 字节”确定核数：
        // (8, 2048) float32 只有 64KB，用 8 个核即可，避免 48/64 个核各搬几百字节时
        // 多核调度开销成为主耗时；数据量增大后 usedCoreNum 自然涨到 coreNum
        usedCoreNum = CeilDiv(totalNum * typeSize, TARGET_BYTES_PER_CORE);
        if (usedCoreNum < 1) {
            usedCoreNum = 1;
        }
        if (usedCoreNum > coreNum) {
            usedCoreNum = coreNum;
        }

        // 多核切分：按核数均分并对齐到 32B，避免非对齐搬运
        blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), alignNum);
        if (blockFactor <= 0) {
            blockFactor = alignNum;
        }
        usedCoreNum = CeilDiv(totalNum, blockFactor);
        if (usedCoreNum > coreNum) {
            usedCoreNum = coreNum;
        }
        if (usedCoreNum < 1) {
            usedCoreNum = 1;
        }
        // 单核内 UB 切分：ubFactor 不超过单核处理量，也不超过 UB 容量
        // 平台上报的 UB 中有一部分被保留，按 3/4 估算可用容量，避免 InitBuffer 越界
        const int64_t usableUbSize = static_cast<int64_t>(ubSize) * 3 / 4;
        int64_t ubFactorMax = usableUbSize / ubBytesPerElem;
        ubFactor = FloorAlign(ubFactorMax, alignNum);
        if (ubFactor > blockFactor) {
            ubFactor = blockFactor;
        }
        if (ubFactor <= 0) {
            ubFactor = alignNum;
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->negativeSlope = GetNegativeSlope(context);

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey（fp16 走 MODE_0，fp32 走 MODE_1）
    uint64_t tilingKey = isFp16 ? GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_0)
                                : GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LeakyreluCompileInfo {};

IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);

} // namespace optiling