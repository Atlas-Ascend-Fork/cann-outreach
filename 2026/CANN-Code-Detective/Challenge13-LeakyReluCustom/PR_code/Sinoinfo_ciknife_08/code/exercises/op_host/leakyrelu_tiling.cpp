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
constexpr int64_t TYPE_SIZE = 4;           // float32 字节数
constexpr int64_t HALF_TYPE_SIZE = 2;      // float16/bfloat16 字节数
constexpr int64_t UB_BLOCK_BYTES = 32;     // Vector 数据块大小（字节），切分需按此对齐
constexpr int64_t UB_BUFFER_COUNT = 4;     // 输入/输出队列各双缓冲，共 4 个 UB buffer
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024; // 每核最小数据量，避免小数据过度切分
constexpr int64_t VECTOR_REPEAT_BYTES = 256;  // 单次向量 repeat 的数据量（字节）
constexpr int64_t MAX_REPEAT_TIMES = 255;     // 单条向量指令最大 repeat 次数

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

    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    OP_CHECK_IF(
        rawTilingData->GetCapacity() < sizeof(LeakyreluTilingData),
        OP_LOGE(context, "Tiling buffer is too small"),
        return ge::GRAPH_FAILED);

    LeakyreluTilingData* tiling = context->GetTilingData<LeakyreluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 读取属性 negative_slope（op_def 中注册的第 0 个属性，float 类型）
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* negativeSlope = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, negativeSlope);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    // 总元素数：输入 shape 逐维相乘（标量按 {1} 处理）
    const gert::Shape xShape = EnsureNotScalar(inputShape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < xShape.GetDimNum(); i++) {
        totalNum *= xShape.GetDim(i);
    }

    // 数据类型字节数：float16/bfloat16 为 2 字节，float32 为 4 字节
    ge::DataType dataType = inputDesc->GetDataType();
    bool isHalf = (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16);
    int64_t typeSize = isHalf ? HALF_TYPE_SIZE : TYPE_SIZE;

    // 一个 32 字节数据块对应的元素数（float32 为 8，float16 为 16）
    int64_t alignElems = UB_BLOCK_BYTES / typeSize;

    // 单个 UB buffer 可容纳的元素上限：
    // 1) 输入/输出各双缓冲共 4 个 buffer，充分利用 UB 空间
    // 2) 不超过单条向量指令 255 次 repeat 的处理量，避免指令内部二次拆分
    int64_t ubCapBySize = static_cast<int64_t>(ubSize) / (UB_BUFFER_COUNT * typeSize);
    int64_t ubCapByRepeat = MAX_REPEAT_TIMES * VECTOR_REPEAT_BYTES / typeSize;
    int64_t ubFactor = FloorAlign((ubCapBySize < ubCapByRepeat) ? ubCapBySize : ubCapByRepeat, alignElems);
    OP_CHECK_IF(ubFactor <= 0, OP_LOGE(context, "ubFactor is 0"), return ge::GRAPH_FAILED);

    // 核数：不超过硬件核数，且每核数据量不低于最小切分阈值，避免小数据过度切分
    int64_t useCoreNum = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
    useCoreNum = (useCoreNum > coreNum) ? coreNum : useCoreNum;
    useCoreNum = (useCoreNum < 1) ? 1 : useCoreNum;

    // 每核数据量按 32 字节对齐，保证各核 GM 起止不与其他核共享同一数据块
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, useCoreNum), alignElems);
    useCoreNum = (blockFactor > 0) ? CeilDiv(totalNum, blockFactor) : 1;

    // 单次 UB 循环不超过单核数据量，数据量小时单循环完成
    ubFactor = (ubFactor > blockFactor) ? blockFactor : ubFactor;

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->negativeSlope = *negativeSlope; // 属性写入 tilingData，下发到 kernel 侧
    rawTilingData->SetDataSize(sizeof(LeakyreluTilingData));

    context->SetBlockDim(static_cast<uint32_t>(useCoreNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (isHalf) {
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
