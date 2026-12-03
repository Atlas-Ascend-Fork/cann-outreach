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
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
// 一个 UB DataBlock 的字节数
constexpr int64_t UB_BLOCK_SIZE = 32;
// kernel 中 input/output 队列均为双缓冲
constexpr int64_t BUFFER_NUM = 2;
// 910B 上 512B 对齐的 DMA 带宽显著优于 32B 对齐
constexpr int64_t CACHE_LINE_BYTES = 512;
// 每核至少处理的数据量：小于该值时 DMA 处于低效区间，且多核调度开销占比升高
// 16KB 为官方 ops-nn ReLU tiling 的取值（910B 上 >4KB 单次搬运效率才“好”）
constexpr int64_t MIN_BYTES_PER_CORE = 16 * 1024;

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

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    // 总元素数 = shape 各维乘积（标量按 1 个元素处理）
    const gert::Shape& shape = EnsureNotScalar(xShape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        totalNum *= shape.GetDim(i);
    }

    ge::DataType dtype = inputDesc->GetDataType();
    bool isFp16 = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16);
    int64_t typeSize = isFp16 ? 2 : TYPE_SIZE;
    int64_t alignNum = UB_BLOCK_SIZE / typeSize;

    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    if (totalNum <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
    } else {
        // 按“每核至少 MIN_BYTES_PER_CORE”选核数：小 shape 不拉起大量核，避免多核调度开销，
        // 同时保证单核搬运量落在 DMA 高效区间；每核元素数再按 512B cache line 对齐
        int64_t totalBytes = totalNum * typeSize;
        int64_t targetCoreNum = CeilDiv(totalBytes, MIN_BYTES_PER_CORE);
        if (targetCoreNum < 1) {
            targetCoreNum = 1;
        }
        if (targetCoreNum > coreNum) {
            targetCoreNum = coreNum;
        }
        int64_t cacheLineNum = CACHE_LINE_BYTES / typeSize;
        int64_t blockFactor = CeilAlign(CeilDiv(totalNum, targetCoreNum), cacheLineNum);
        if (blockFactor <= 0) {
            blockFactor = cacheLineNum;
        }
        int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
        if (usedCoreNum <= 0) {
            usedCoreNum = 1;
        }
        if (usedCoreNum > coreNum) {
            usedCoreNum = coreNum;
        }

        // UB 可容纳的单块元素数：输入/输出队列各 BUFFER_NUM 份缓冲
        int64_t maxUbFactor =
            FloorAlign(static_cast<int64_t>(ubSize) / (BUFFER_NUM * 2 * typeSize), alignNum);
        if (maxUbFactor < alignNum) {
            maxUbFactor = alignNum;
        }
        // 目标 shape 下 ubFactor == blockFactor，每核一次搬运/计算/回写，流水最短
        int64_t ubFactor = blockFactor < maxUbFactor ? blockFactor : maxUbFactor;

        tiling->totalNum = totalNum;
        tiling->blockFactor = blockFactor;
        tiling->ubFactor = ubFactor;
        context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    }

    // 根据输入 dtype 选择 tilingKey：fp16 -> mode 0，fp32 -> mode 1
    uint64_t tilingKey = isFp16 ? GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_0) :
                                 GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_1);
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
