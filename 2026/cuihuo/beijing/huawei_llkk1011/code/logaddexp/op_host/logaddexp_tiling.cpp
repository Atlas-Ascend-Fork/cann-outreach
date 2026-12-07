/*!
 * \file logaddexp_tiling.cpp
 * \brief Logaddexp 算子 Tiling 实现
 *
 * Tiling 策略：
 *   1) 将 1~2 维 shape 展平为总元素数 totalLength；
 *   2) 多核均匀切分：blockDim = min(AI Core 数, totalLength)，
 *      coreDataLength = totalLength / blockDim，余数分配给前 tailCoreNum 个核，
 *      从而任意 N 都不会出现某核空转或负载严重不均；
 *   3) 单核内按 UB 容量反推 ubTileLength：
 *        UB 同时驻留 x(2 缓冲) + y(2 缓冲) + z(2 缓冲) + 临时量(1)，共 7 个 float 缓冲，
 *        按每元素 28B 估算，取 UB 的 80% 作为预算，再按 8 元素(32B)对齐；
 *   4) 单核循环 ceil(该核元素数 / ubTileLength)，最后一块（尾块）可能不对齐，
 *      kernel 侧用 DataCopyPad 处理，避免越界。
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

// ---- UB 预算与分块常量 ----
// 同时驻留的 float 缓冲块数：x ping-pong(2) + y ping-pong(2) + z ping-pong(2) + 临时量(1)
constexpr int64_t FLOAT_BUFFER_NUM = 7;
constexpr int64_t ELEM_BYTES = 4;                       // float32 每元素 4 字节
constexpr int64_t ELEM_ALIGN = 8;                       // 32B / 4B = 8 元素对齐
constexpr int64_t UB_BUDGET_NUM = 4;                    // UB 预算比例分子（4/5 = 80%）
constexpr int64_t UB_BUDGET_DEN = 5;                    // UB 预算比例分母
// 每元素需 7 个 float 缓冲 = 28 字节。用乘以 8 的整数形式便于整除：
//   PER_ELEM_X8 = FLOAT_BUFFER_NUM*4*8 = 224
constexpr int64_t PER_ELEM_X8 = FLOAT_BUFFER_NUM * ELEM_BYTES * 8;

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

// 将输入 0 的 shape 展平，得到总元素数
static ge::graphStatus GetTotalLength(gert::TilingContext* context, int64_t& totalLength)
{
    const gert::StorageShape* storageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, storageShape);
    const gert::Shape& shape = storageShape->GetStorageShape();
    int64_t total = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t dim = shape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "negative dim is not supported"), return ge::GRAPH_FAILED);
        total *= dim;
    }
    totalLength = total;
    return ge::GRAPH_SUCCESS;
}

// 根据 UB 容量反推单次循环可处理的元素数
static int64_t CalcUbTileLength(uint64_t ubSize)
{
    int64_t budgetBytes = static_cast<int64_t>(ubSize) * UB_BUDGET_NUM / UB_BUDGET_DEN;
    // tile = budgetBytes / (PER_ELEM_X8 / 8) = budgetBytes * 8 / PER_ELEM_X8
    int64_t tile = budgetBytes * 8 / PER_ELEM_X8;
    tile = (tile / ELEM_ALIGN) * ELEM_ALIGN;   // 向下 8 元素对齐
    if (tile < ELEM_ALIGN) {
        tile = ELEM_ALIGN;
    }
    return tile;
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

    int64_t totalLength = 0;
    OP_CHECK_IF(
        GetTotalLength(context, totalLength) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetTotalLength error"),
        return ge::GRAPH_FAILED);

    // 多核切分：不少于 1 个核，不多于总元素数
    int64_t blockDim = coreNum;
    if (totalLength < blockDim) {
        blockDim = totalLength;
    }
    if (blockDim < 1) {
        blockDim = 1;
    }

    tiling->totalLength = totalLength;
    tiling->blockDim = blockDim;
    tiling->coreDataLength = totalLength / blockDim;
    tiling->tailCoreNum = totalLength % blockDim;
    tiling->ubTileLength = CalcUbTileLength(ubSize);

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 当前算子仅支持 float32，统一使用 schMode = 1 的 Kernel 实例
    uint64_t tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1);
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
