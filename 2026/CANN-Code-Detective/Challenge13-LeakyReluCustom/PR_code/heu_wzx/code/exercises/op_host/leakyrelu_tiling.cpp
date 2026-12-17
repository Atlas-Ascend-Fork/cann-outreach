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
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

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

static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
{
    // TODO: 实现 Tiling 逻辑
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

    tiling->totalNum = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* negativeSlope = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, negativeSlope);
    tiling->negative_slope = *negativeSlope;

    // 根据输入 dtype 选择 tilingKey 与一个 32B block 容纳的元素数
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    int64_t elemsPerBlock;
    uint64_t tilingKey;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16) {
        // 2 字节：一个 32B block 装得下 16 个元素
        tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_0);
        elemsPerBlock = 16;
    } else {
        // 4 字节：一个 32B block 装得下 8 个元素
        tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_1);
        elemsPerBlock = 8;
    }
    tiling->elemsPerBlock = elemsPerBlock;

    // 按 block 粒度均分多核：数据量小于核数时收缩核数；空输入只起 1 个核直接返回
    int64_t totalBlocks = CeilDiv(tiling->totalNum, elemsPerBlock);
    int64_t usedCores = 1;
    int64_t perCoreBlocks = 0;
    int64_t tailBlocks = 0;
    if (tiling->totalNum > 0) {
        usedCores = totalBlocks < coreNum ? totalBlocks : coreNum;
        perCoreBlocks = totalBlocks / usedCores;
        tailBlocks = totalBlocks - perCoreBlocks * usedCores;
    }
    tiling->perCoreBlocks = perCoreBlocks;
    tiling->tailBlocks = tailBlocks;

    // 每次 UB 循环处理元素数（32B 对齐）。
    // UB 预算：double buffer 输入/输出队列 + half 场景两块 float 中间缓冲，合计每元素 16B，
    // 再留 10% 余量给框架占用
    int64_t ubCap = ubSize * 9 / 10 / 16 / elemsPerBlock * elemsPerBlock;
    int64_t maxCoreElems = (perCoreBlocks + (tailBlocks > 0 ? 1 : 0)) * elemsPerBlock;
    tiling->ubFactor = ubCap < maxCoreElems ? ubCap : maxCoreElems;
    if (tiling->ubFactor <= 0) {
        // 空输入兜底：kernel 侧 coreBlocks 为 0 直接返回，不会用到此值做搬运
        tiling->ubFactor = elemsPerBlock;
    }

    context->SetBlockDim(usedCores);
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
