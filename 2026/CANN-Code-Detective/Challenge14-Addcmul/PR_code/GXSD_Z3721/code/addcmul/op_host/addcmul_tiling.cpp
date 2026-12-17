/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 *
 * y = input + value * x1 * x2
 * - 按 AIV 核数把 totalNum 切成 blockFactor 的整块，尾核自然缩短；
 * - 每核内部按 ubFactor 再切 UB tile，ubFactor 以 32B 元素数为对齐单位；
 * - blockFactor / ubFactor 对齐后，每个核的 GM 起点天然 32B 对齐；
 * - tilingKey：float16 -> mode 0（half 实例），float32 -> mode 1（float 实例）。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
// UB 预算：float 路径 8 份队列 tile（3 in + 1 out，双缓冲）+ 1 份 VECCALC = 9 份 4B；
// half/bf16 路径 8 份 2B 队列 + 2 份 4B fp32 临时区 = 24B/元素。
constexpr int64_t BYTES_PER_ELEMENT_FP32 = 36;
constexpr int64_t BYTES_PER_ELEMENT_FP16 = 24;
// UB 预留 10% 给框架/系统保留区
constexpr int64_t UB_BUDGET_DENOM = 10;
constexpr float DEFAULT_VALUE = 1.0f;
// 小张量按「每核至少 2048 元素」收敛 blockDim：16K 元素时 8 核。
// A2 msprof 实测 kernel 时间：fp32 8 核 2.72us < 4 核 2.96us < 16 核 3.16us < 2 核 7.3us；
// fp16 8 核与 4 核持平（~2.78us）。
constexpr int64_t MIN_ELEMS_PER_CORE = 4096;

static inline int64_t AlignUpValue(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

static inline int64_t AlignDownValue(int64_t value, int64_t align)
{
    return value / align * align;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    ubSize = 0;
    coreNum = 0;
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum must be positive"), return ge::GRAPH_FAILED);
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

// 所有 storage dim 的乘积；负数/溢出的 shape 返回 false。
static bool TotalElementCount(const gert::Shape& shape, int64_t& totalNum)
{
    totalNum = 1;
    for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
        const int64_t length = shape.GetDim(dim);
        if (length < 0) {
            return false;
        }
        if (length != 0 && totalNum > INT64_MAX / length) {
            return false;
        }
        totalNum *= length;
    }
    return true;
}

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // dtype 域：float32 / float16（与 addcmul_def.cpp 的 DataType 列表一致）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "Addcmul supports float32/float16 only"), return ge::GRAPH_FAILED);
    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    // 一个 32B block 内的元素数，作为 block/ub 的对齐单位
    const int64_t alignElements = GetUbBlockSize(context) / typeSize;

    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    int64_t totalNum = 0;
    OP_CHECK_IF(!TotalElementCount(inputShape->GetStorageShape(), totalNum),
        OP_LOGE(context, "input shape is negative or overflows int64"), return ge::GRAPH_FAILED);

    // value 属性：缺省按 torch 语义取 1.0
    float value = DEFAULT_VALUE;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* valuePtr = attrs->GetFloat(0);
        if (valuePtr != nullptr) {
            value = *valuePtr;
        }
    }

    // 每核元素块：按有效核数均分后向 32B 元素边界对齐，保证每核 GM 起点 32B 对齐
    int64_t activeCoreNum = coreNum;
    if (totalNum > 0) {
        activeCoreNum = totalNum / MIN_ELEMS_PER_CORE;
        if (activeCoreNum < 1) {
            activeCoreNum = 1;
        }
        if (activeCoreNum > coreNum) {
            activeCoreNum = coreNum;
        }
    }
    int64_t blockFactor = alignElements;
    int64_t blockDim = 1;
    if (totalNum > 0) {
        blockFactor = AlignUpValue(CeilDiv(totalNum, activeCoreNum), alignElements);
        blockDim = CeilDiv(totalNum, blockFactor);
        if (blockDim > activeCoreNum) {
            blockDim = activeCoreNum;
        }
        if (blockDim < 1) {
            blockDim = 1;
        }
    } else {
        // 空张量：固定 1 个 block 的空任务，launch 不提前 return
        blockDim = 1;
        blockFactor = 1;
    }

    // UB tile：float 9 份 4B / fp16 8 份 2B + 2 份 4B，预留 10% UB 给系统
    const int64_t perElementBytes = dtype == ge::DT_FLOAT16 ? BYTES_PER_ELEMENT_FP16 : BYTES_PER_ELEMENT_FP32;
    const int64_t budget = static_cast<int64_t>(ubSize) - static_cast<int64_t>(ubSize) / UB_BUDGET_DENOM;
    int64_t ubFactor = alignElements;
    if (totalNum > 0) {
        int64_t ubCap = AlignDownValue(budget / perElementBytes, alignElements);
        if (ubCap < alignElements) {
            ubCap = alignElements;
        }
        ubFactor = blockFactor < ubCap ? blockFactor : ubCap;
        ubFactor = AlignDownValue(ubFactor, alignElements);
        if (ubFactor < alignElements) {
            ubFactor = alignElements;
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->value = value;
    tiling->reserved = 0;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    const uint64_t tilingKey = dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
