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
constexpr int64_t BUFFER_NUM = 2;  // 与 kernel 中的 BUFFER_NUM 保持一致
// 每个核至少处理的元素个数：小 shape 时减少核数，避免多核调度开销超过并行收益
constexpr int64_t MIN_ELEMS_PER_CORE = 1024;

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

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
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

    SiluTilingData* tiling = context->GetTilingData<SiluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dataType = inputDesc->GetDataType();
    const bool isFp16 = (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16);
    const int64_t typeSize = isFp16 ? 2 : 4;

    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape& inputShape = EnsureNotScalar(inputShapePtr->GetStorageShape());
    int64_t totalNum = inputShape.GetShapeSize();
    if (totalNum < 0) {
        totalNum = 0;
    }

    // 按 32B 对齐计算每次搬运/计算的元素个数
    int64_t alignNum = static_cast<int64_t>(GetUbBlockSize(context)) / typeSize;
    if (alignNum <= 0) {
        alignNum = 1;
    }

    int64_t blockFactor = 1;
    int64_t ubFactor = 1;
    int64_t usedCoreNum = 1;
    if (totalNum > 0) {
        // 按每核至少 MIN_ELEMS_PER_CORE 个元素收敛核数（只减不增）
        int64_t targetCoreNum = CeilDiv(totalNum, MIN_ELEMS_PER_CORE);
        if (targetCoreNum < 1) {
            targetCoreNum = 1;
        }
        if (targetCoreNum < coreNum) {
            coreNum = targetCoreNum;
        }

        // UB 空间：输入/输出各 BUFFER_NUM 块；fp16 内部转 fp32 计算，额外需要 2 块 float 中间结果
        const int64_t bytesPerElem = BUFFER_NUM * 2 * typeSize + (isFp16 ? 2 * static_cast<int64_t>(sizeof(float))
                                                                        : static_cast<int64_t>(sizeof(float)));
        ubFactor = FloorAlign(static_cast<int64_t>(ubSize) / bytesPerElem, alignNum);
        if (ubFactor < alignNum) {
            ubFactor = alignNum;
        }

        blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignNum);
        usedCoreNum = CeilDiv(totalNum, blockFactor);
        if (usedCoreNum < 1) {
            usedCoreNum = 1;
        }
        if (usedCoreNum > coreNum) {
            usedCoreNum = coreNum;
        }
        if (ubFactor > blockFactor) {
            ubFactor = blockFactor;
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (isFp16) {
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
