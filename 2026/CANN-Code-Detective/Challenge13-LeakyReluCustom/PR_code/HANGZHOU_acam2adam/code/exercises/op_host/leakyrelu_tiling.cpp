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

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const int64_t totalNum = static_cast<int64_t>(EnsureNotScalar(inputShape->GetOriginShape()).GetShapeSize());

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    OP_CHECK_IF(
        dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "Leakyrelu only supports float32/float16, got dtype %d", static_cast<int32_t>(dtype)),
        return ge::GRAPH_FAILED);
    const int64_t typeSize = (dtype == ge::DT_FLOAT) ? TYPE_SIZE : TYPE_SIZE / 2;

    // 属性 negative_slope（float，必选），经 tilingData 下发到 kernel 侧
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* negativeSlope = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, negativeSlope);
    tiling->negativeSlope = *negativeSlope;

    tiling->totalNum = totalNum;

    if (totalNum <= 0) {
        tiling->blockFactor = 0;
        tiling->ubFactor = 1;
        context->SetBlockDim(1);
        uint64_t tilingKey;
        if (dtype == ge::DT_FLOAT16) {
            tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_0);
        } else {
            tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_1);
        }
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 按每核最小处理量选择核数：小数据量少核、单轮 UB 循环即可完成，减少启动与循环开销
    constexpr int64_t MIN_ELEMS_PER_CORE = 4096;
    int64_t realCoreNum = CeilDiv(totalNum, MIN_ELEMS_PER_CORE);
    if (realCoreNum > coreNum) {
        realCoreNum = coreNum;
    }
    if (realCoreNum < 1) {
        realCoreNum = 1;
    }
    if (realCoreNum > totalNum) {
        realCoreNum = totalNum;
    }

    // 每个核处理的元素数量；kernel 侧按 blockFactor 计算各核偏移与尾块
    const int64_t blockFactor = CeilDiv(totalNum, realCoreNum);

    // 每核每轮 UB 循环处理的元素数量：
    // UB 占用 = 输入队列(2块) + 输出队列(2块) + 临时 buffer(min(x,0))，
    // 共 5 * ubFactor * typeSize 字节，需不超过 ubSize
    constexpr int64_t QUEUE_BUFFER_NUM = 2;
    constexpr int64_t QUEUE_COUNT = 2;
    constexpr int64_t TEMP_BUFFER_COUNT = 1;
    int64_t ubFactor = static_cast<int64_t>(
        ubSize / static_cast<uint64_t>((QUEUE_COUNT * QUEUE_BUFFER_NUM + TEMP_BUFFER_COUNT) * typeSize));
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }
    // 对齐到向量单元处理宽度（fp32: 32 个元素，fp16: 64 个元素）
    const int64_t alignNum = (typeSize == TYPE_SIZE) ? 32 : 64;
    if (ubFactor >= alignNum) {
        ubFactor = FloorAlign(ubFactor, alignNum);
    }
    if (ubFactor < 1) {
        ubFactor = 1;
    }

    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(realCoreNum);

    // 根据输入 dtype 选择 tilingKey（fp16 -> MODE_0(half)，fp32 -> MODE_1(float)）
    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT16) {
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
