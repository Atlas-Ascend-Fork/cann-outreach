/*!
 * \file silu_tiling.cpp
 * \brief Silu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
// 每核至少处理的元素数。小 shape 上多核块调度开销远大于并行收益，
// 实测 16K 元素：1 核/6.2us、4 核/4.9us、8 核/6.1us、满载 48 核/15.5us，
// 故按"每核不少于 MIN_ELEMS_PER_CORE 个元素"限制参与切分的核数。
constexpr int64_t MIN_ELEMS_PER_CORE = 4096;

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

// 每个元素在 UB 上占用的字节数：输入/输出各一份（BUFFER_NUM 由 UB 分配时保证），
// 半精度时额外占用 2 份 fp32 中间 buffer
static inline int64_t GetUbBytesPerElement(uint32_t dtypeSize)
{
    // 输入/输出队列各 BUFFER_NUM 块
    int64_t bytes = static_cast<int64_t>(dtypeSize) * 2 * 2;
    if (dtypeSize == 2U) {
        // 半精度额外占用 2 份 fp32 中间 buffer
        bytes += static_cast<int64_t>(TYPE_SIZE) * 2;
    }
    return bytes;
}

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
{
    // 平台信息与 workspace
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

    SiluTilingData* tiling = context->GetTilingData<SiluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 1. 输入 dtype 与 shape -> 总元素数
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const gert::StorageShape* xStorageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorageShape);
    const gert::Shape& xShape = EnsureNotScalar(xStorageShape->GetStorageShape());

    int64_t totalNum = 1;
    for (size_t i = 0; i < xShape.GetDimNum(); i++) {
        totalNum *= xShape.GetDim(i);
    }

    // 2. 按 dtype 计算对齐粒度与多核切分
    const uint32_t dtypeSize = (inputDesc->GetDataType() == ge::DT_FLOAT) ? 4U : 2U;
    const int64_t alignFactor = static_cast<int64_t>(GetUbBlockSize(context)) / static_cast<int64_t>(dtypeSize);

    int64_t blockFactor = 1;
    int64_t ubFactor = alignFactor;
    int64_t usedCoreNum = 1;
    if (totalNum > 0) {
        // 小 shape 直接单核，避免核间切分粒度过细
        int64_t splitCoreNum = (totalNum < MIN_SPLIT_THRESHOLD) ? 1 : coreNum;
        // 每核工作量下限，避免小 shape 被切得过碎（块调度开销压过并行收益）
        int64_t workLimitedCores = CeilDiv(totalNum, MIN_ELEMS_PER_CORE);
        if (workLimitedCores < 1) {
            workLimitedCores = 1;
        }
        if (splitCoreNum > workLimitedCores) {
            splitCoreNum = workLimitedCores;
        }
        if (splitCoreNum > totalNum) {
            splitCoreNum = totalNum;
        }
        blockFactor = CeilAlign(CeilDiv(totalNum, splitCoreNum), alignFactor);
        usedCoreNum = CeilDiv(totalNum, blockFactor);

        // 单次 UB 循环处理元素数：blockFactor 按每核分块数均分，且不超过 UB 容量
        int64_t maxUbFactor = FloorAlign(static_cast<int64_t>(ubSize) / GetUbBytesPerElement(dtypeSize), alignFactor);
        if (maxUbFactor < alignFactor) {
            maxUbFactor = alignFactor;
        }
        ubFactor = (blockFactor < maxUbFactor) ? blockFactor : maxUbFactor;
    }

    // 3. 设置 tiling 数据
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(usedCoreNum);

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDescForKey = context->GetInputDesc(0);
    if (inputDescForKey != nullptr && (inputDescForKey->GetDataType() == ge::DT_FLOAT16 || inputDescForKey->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling
