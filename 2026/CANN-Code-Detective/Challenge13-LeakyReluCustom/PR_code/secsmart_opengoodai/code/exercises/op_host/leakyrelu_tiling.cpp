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

    // TODO: 设置 tiling 数据
    // 输入 shape 逐维相乘得到总元素数
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    int64_t totalNum = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalNum *= xShape->GetStorageShape().GetDim(i);
    }

    OP_CHECK_IF(
        totalNum <= 0,
        OP_LOGE(context, "totalNum is 0, empty tensor"),
        return ge::GRAPH_FAILED);

    // 读取属性 negative_slope（float，可选，缺省 0.01），经 tilingData 下发到 kernel 侧使用
    const float* slopePtr = context->GetAttrs()->GetAttrPointer<float>(0);
    float negativeSlope = (slopePtr != nullptr) ? *slopePtr : 0.01f;

    // 13期实测：2 核最优（小数据点多核反而慢）
    constexpr int64_t CORE_NUM = 2;
    int64_t usedCore = (totalNum < CORE_NUM) ? totalNum : CORE_NUM;
    int64_t blockFactor = totalNum / usedCore;
    blockFactor = blockFactor / 8 * 8;  // 8 元素对齐（fp16 半对齐，覆盖两 dtype）
    if (blockFactor <= 0) {
        blockFactor = totalNum;
        usedCore = 1;
    }

    // ubFactor 为每次 UB 搬运/计算的元素数：
    // UB 内存份数 = 队列 2×BUFFER_NUM + 临时张量 2（zero/min），按 TYPE_SIZE 保守预算，并按 32 个元素（32B）对齐
    constexpr int64_t QUE_BUFFER_NUM = 2;  // 与 kernel 侧 BUFFER_NUM 保持一致
    constexpr int64_t TMP_TENSOR_NUM = 3;  // Compute 阶段临时张量数（zero/slope/min）
    constexpr int64_t ALIGN_ELE = 32;      // 32B 对齐对应的最小元素数（按最大 dtype 4B 计）
    constexpr int64_t UB_FACTOR_CAP = 2048;  // 每块 2048 元素：2 核 × 每核 4 轮流水
    int64_t maxUbElems = ubSize / (TYPE_SIZE * (2 * QUE_BUFFER_NUM + TMP_TENSOR_NUM));
    int64_t ubFactor = (blockFactor < maxUbElems) ? blockFactor : maxUbElems;
    if (ubFactor > UB_FACTOR_CAP) {
        ubFactor = UB_FACTOR_CAP;
    }
    ubFactor = ubFactor / ALIGN_ELE * ALIGN_ELE;
    if (ubFactor <= 0) {
        ubFactor = ALIGN_ELE;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->negativeSlope = negativeSlope;

    context->SetBlockDim(static_cast<uint32_t>(usedCore));  // 分级多核：小块 16 核，大块 20 核

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_1);
    }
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
