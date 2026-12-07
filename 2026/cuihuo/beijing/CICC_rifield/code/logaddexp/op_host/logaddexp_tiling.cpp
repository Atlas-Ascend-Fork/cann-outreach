/*!
 * \file logaddexp_tiling.cpp
 * \brief Logaddexp 算子 Tiling 实现
 */

#include <algorithm>
#include <cstdint>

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

namespace {
constexpr uint32_t WS_SYS_SIZE = 0U;
// GM 侧搬运对齐粒度：按 512B 对齐，使每个核/每块的首地址都落在整条 cacheline 上
constexpr int64_t ALIGN_BYTES = 512;
// 单核最少处理的数据量：小 tensor 不做过细切分，避免块调度与 DMA 启动开销成为主耗时
constexpr int64_t MIN_BYTES_PER_CORE = 16384;
// 单核最多处理的数据量：中等规模 shape 的核数上限曲线封顶值
constexpr int64_t MAX_BYTES_PER_CORE = 65536;
// UB 预留空间，用于各 buffer 的块对齐补齐（分块粒度已按 512B 对齐，浪费仅在 32B 量级）
constexpr int64_t UB_RESERVE_BYTES = 2048;
// 单次 UB 迭代占用的 buffer 数：x/y/z 三个队列各双缓冲，kernel 里 y 缓冲复用为临时 buffer
constexpr int64_t UB_BUFFER_NUM = 6;

inline int64_t CeilDivI(int64_t value, int64_t align)
{
    return (value + align - 1) / align;
}

inline int64_t AlignUpI(int64_t value, int64_t align)
{
    return CeilDivI(value, align) * align;
}

inline int64_t AlignDownI(int64_t value, int64_t align)
{
    return (value / align) * align;
}
} // namespace

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 平台属性（AIV 核数、UB 容量）在进程内固定，缓存后省掉每次 tiling 的平台查询开销
    static uint64_t cachedUbSize = 0;
    static int64_t cachedCoreNum = 0;
    if (cachedUbSize != 0 && cachedCoreNum > 0) {
        ubSize = cachedUbSize;
        coreNum = cachedCoreNum;
        return ge::GRAPH_SUCCESS;
    }
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    cachedUbSize = ubSize;
    cachedCoreNum = coreNum;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static int64_t GetInputTotalNum(gert::TilingContext* context)
{
    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return -1;
    }
    const gert::Shape& shape = xShape->GetStorageShape();
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t dim = shape.GetDim(i);
        if (dim < 0) {
            return -1;
        }
        totalNum *= dim;
    }
    return totalNum;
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

    int64_t totalNum = GetInputTotalNum(context);
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "get input shape failed"), return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    OP_CHECK_IF(
        dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16,
        OP_LOGE(context, "unsupported dtype"),
        return ge::GRAPH_FAILED);
    const int64_t typeSize = (dtype == ge::DT_FLOAT) ? 4 : 2;
    // 保证每个核的起始偏移、每次 UB 迭代的偏移都落在对齐粒度上
    const int64_t alignElem = ALIGN_BYTES / typeSize;

    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    int64_t usedCores = 1;
    if (totalNum > 0) {
        // 多核切分：每核数据量随总量增长（16KB 起步，64KB 封顶）。
        // 小数据 (<256KB) 维持 16KB/核的细粒度，核数随数据线性扩展；
        // 中等数据每核最多 64KB，明显减核——实测该区间块调度与核启动开销
        // 超过多核带来的带宽收益，冠军方案在此区间耗时仅为点1 的 1.78 倍
        // 而细粒度切分为 2.31 倍；大数据 (>2.5MB) 仍切满全部核吃满带宽。
        const int64_t totalBytes = totalNum * typeSize;
        int64_t perCoreBytes = totalBytes / 4;
        if (perCoreBytes < MIN_BYTES_PER_CORE) {
            perCoreBytes = MIN_BYTES_PER_CORE;
        }
        if (perCoreBytes > MAX_BYTES_PER_CORE) {
            perCoreBytes = MAX_BYTES_PER_CORE;
        }
        int64_t sizeLimitedCores = CeilDivI(totalBytes, perCoreBytes);
        usedCores = (sizeLimitedCores < coreNum) ? sizeLimitedCores : coreNum;
        blockFactor = AlignUpI(CeilDivI(totalNum, usedCores), alignElem);
        usedCores = CeilDivI(totalNum, blockFactor);

        // UB 一次能容纳的最大分块：去掉预留后按 6 个 buffer 均分
        const int64_t ubAvailable = static_cast<int64_t>(ubSize) - UB_RESERVE_BYTES;
        OP_CHECK_IF(ubAvailable <= 0, OP_LOGE(context, "ubSize is too small"), return ge::GRAPH_FAILED);
        int64_t maxUbFactor = AlignDownI(ubAvailable / (UB_BUFFER_NUM * typeSize), alignElem);
        OP_CHECK_IF(maxUbFactor <= 0, OP_LOGE(context, "ubFactor is invalid"), return ge::GRAPH_FAILED);
        if (maxUbFactor > blockFactor) {
            maxUbFactor = blockFactor;
        }
        // 均衡分块：先把块数压到最少，再把 blockFactor 均分到各块，
        // 避免出现只为几个元素再跑一整轮流水（含一次完整搬运启动）的超小尾块
        const int64_t tileCount = CeilDivI(blockFactor, maxUbFactor);
        ubFactor = AlignUpI(CeilDivI(blockFactor, tileCount), alignElem);
        if (ubFactor > maxUbFactor) {
            ubFactor = maxUbFactor;
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCores));

    // 根据输入 dtype 选择 tilingKey：half/bf16 走 MODE_0，float 走 MODE_1
    uint64_t tilingKey = (typeSize == 4) ? GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1)
                                         : GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_0);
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
