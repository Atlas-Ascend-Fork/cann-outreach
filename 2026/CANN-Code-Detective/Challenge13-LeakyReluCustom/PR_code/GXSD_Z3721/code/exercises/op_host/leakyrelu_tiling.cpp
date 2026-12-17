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
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_ALIGN_BYTES = 32;              // 32B 对齐粒度
constexpr int64_t UB_BYTES_PER_ELEM = 32;           // 每元素 UB 预算（双缓冲队列 + fp32 scratch + mask，保守值）
constexpr int64_t UB_RESERVED_BYTES = 8192;         // UB scratch 预留
constexpr int64_t MIN_SPLIT_THRESHOLD_ELEMS = 4096; // 单核最小切分元素数（16K 元素开 4 核，A2 实测 kernel 1.86~1.96us）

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
    uint64_t ubSize = 0U;
    int64_t coreNum = 0;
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

    // 输入 dtype 决定 tilingKey 与元素字节数
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();

    int64_t typeSize = 0;
    uint64_t tilingKey = 0U;
    if (dtype == ge::DT_FLOAT16) {
        typeSize = 2;
        tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_0); // half kernel
    } else if (dtype == ge::DT_FLOAT) {
        typeSize = 4;
        tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_1); // float kernel
    } else {
        OP_LOGE(context, "Leakyrelu tiling: unsupported input dtype %d", static_cast<int32_t>(dtype));
        return ge::GRAPH_FAILED;
    }

    // totalNum：标量按 1 个元素处理，空张量 totalNum = 0
    const gert::StorageShape* inputStorageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStorageShape);
    gert::Shape inputShape = EnsureNotScalar(inputStorageShape->GetShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < inputShape.GetDimNum(); ++i) {
        totalNum *= inputShape.GetDim(i);
    }
    if (totalNum < 0) {
        OP_LOGE(context, "Leakyrelu tiling: invalid totalNum %ld", static_cast<long>(totalNum));
        return ge::GRAPH_FAILED;
    }

    // negative_slope 属性，缺省与 reference 一致取 0.01
    float negativeSlope = 0.01f;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* slopePtr = attrs->GetAttrPointer<float>(0);
        if (slopePtr != nullptr) {
            negativeSlope = *slopePtr;
        }
    }

    const int64_t alignElems = UB_ALIGN_BYTES / typeSize;

    // 多核切分：小 shape 少开核，blockFactor 32B 对齐
    int64_t blockNum = coreNum;
    if (totalNum < coreNum * MIN_SPLIT_THRESHOLD_ELEMS) {
        blockNum = totalNum > 0 ? CeilDiv(totalNum, MIN_SPLIT_THRESHOLD_ELEMS) : 1;
    }
    if (blockNum < 1) {
        blockNum = 1;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blockNum), alignElems);
    if (blockFactor < alignElems) {
        blockFactor = alignElems; // 空张量/tiny shape 也至少一个对齐块
    }
    int64_t usedBlockNum = totalNum > 0 ? CeilDiv(totalNum, blockFactor) : 1;
    if (usedBlockNum < 1) {
        usedBlockNum = 1;
    }

    // UB 单次循环元素数：受 UB 预算约束，且不超过单核 blockFactor，避免小 shape 过度分配
    int64_t ubFactor = FloorAlign((static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES) / UB_BYTES_PER_ELEM, alignElems);
    if (ubFactor < alignElems) {
        ubFactor = alignElems;
    }
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->negativeSlope = negativeSlope;
    tiling->reserved = 0;

    context->SetBlockDim(static_cast<uint32_t>(usedBlockNum));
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
