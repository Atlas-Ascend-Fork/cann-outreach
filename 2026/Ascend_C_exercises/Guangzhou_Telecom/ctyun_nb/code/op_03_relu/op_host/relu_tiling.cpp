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

// Kernel 侧每个队列的 double buffer 份数
constexpr int64_t BUFFER_NUM = 2;
// 每个核至少处理 4KB 数据
constexpr int64_t MIN_BYTES_PER_CORE = 4096;
// 多核切分按 512 个元素对齐
constexpr int64_t ELEM_ALIGN_FACTOR = 512;
// 单次 Vector 指令 repeat 上限
constexpr int64_t MAX_REPEAT_TIMES = 255;
// 预留少量 UB 余量，避免刚好占满
constexpr int64_t UB_RESERVED_BYTES = 1024;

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

    ReluTilingData* tiling = context->GetTilingData<ReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    // float16/bf16 占 2 字节，float 占 4 字节
    const bool isHalf = (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16);
    const int64_t elemBytes = isHalf ? 2 : 4;

    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape shape = EnsureNotScalar(inputShapePtr->GetStorageShape());
    int64_t totalNum = shape.GetShapeSize();
    if (totalNum < 0) {
        totalNum = 0;
    }
    tiling->totalNum = totalNum;

    // 1. 多核切分：每核至少 4KB，blockFactor 按 512 元素对齐
    int64_t usedCoreNum = 1;
    if (totalNum > 0) {
        int64_t needCoreNum = CeilDiv(totalNum * elemBytes, MIN_BYTES_PER_CORE);
        if (needCoreNum > coreNum) {
            needCoreNum = coreNum;
        }
        if (needCoreNum < 1) {
            needCoreNum = 1;
        }
        int64_t blockFactor = CeilAlign(CeilDiv(totalNum, needCoreNum), ELEM_ALIGN_FACTOR);
        usedCoreNum = CeilDiv(totalNum, blockFactor);
        tiling->blockFactor = blockFactor;
    } else {
        tiling->blockFactor = 1;
    }

    // 2. UB 切分：输入/输出两个队列各 BUFFER_NUM 份，按 256B 对齐
    const int64_t alignFactor = 256 / elemBytes; // 256B 对应元素个数
    int64_t usableUb = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
    if (usableUb <= 0) {
        usableUb = static_cast<int64_t>(ubSize);
    }
    int64_t maxElemNum = usableUb / (2 * BUFFER_NUM * elemBytes);
    int64_t ubFactor = FloorAlign(maxElemNum, alignFactor);
    if (ubFactor < alignFactor) {
        ubFactor = alignFactor;
    }
    // Vector 单条指令 repeat 不超过 255 次
    if (ubFactor > MAX_REPEAT_TIMES * alignFactor) {
        ubFactor = MAX_REPEAT_TIMES * alignFactor;
    }
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey（分派逻辑保持不变）
    uint64_t tilingKey;
    if (isHalf) {
        tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(RELU_TPL_SCH_MODE_1);
    }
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