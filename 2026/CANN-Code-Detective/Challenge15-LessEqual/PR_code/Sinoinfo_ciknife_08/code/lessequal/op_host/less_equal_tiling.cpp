/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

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
constexpr int64_t HETEROGENEOUS_RESERVE_BYTES = 256; // 异构输出/掩码 mask 的额外对齐余量
constexpr int64_t DOUBLE_BUFFER_NUM = 2;             // 队列双缓冲块数（与 kernel 侧 BUFFER_NUM 一致）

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

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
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

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    // 总元素数：输入 shape 逐维相乘（标量按 {1} 处理，两输入同 shape 逐元素比较）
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

    // 单个 UB buffer 可容纳的元素上限。UB 实际占用（含 256 字节对齐取整的放大）：
    //   x1 双缓冲 + x2 双缓冲 = 4 × computeLen × typeSize
    //   + 输出双缓冲 2 × computeLen × 1 字节
    //   + Cast 中转缓冲 1 × computeLen × 2 字节（half）
    // 另受单条向量指令 255 次 repeat 的上限约束。
    constexpr int64_t OUTPUT_BYTES_PER_ELEM = 1;                        // bool
    constexpr int64_t TMP_CAST_BYTES_PER_ELEM = 2;                      // half 中转
    int64_t ubUsable = static_cast<int64_t>(ubSize) - HETEROGENEOUS_RESERVE_BYTES;
    OP_CHECK_IF(ubUsable <= 0, OP_LOGE(context, "ubSize too small"), return ge::GRAPH_FAILED);
    int64_t bytesPerElem = UB_BUFFER_COUNT * typeSize +
                           DOUBLE_BUFFER_NUM * OUTPUT_BYTES_PER_ELEM +
                           TMP_CAST_BYTES_PER_ELEM;
    int64_t ubCapBySize = ubUsable / bytesPerElem;
    int64_t ubCapByRepeat = MAX_REPEAT_TIMES * VECTOR_REPEAT_BYTES / typeSize;
    int64_t ubCap = (ubCapBySize < ubCapByRepeat) ? ubCapBySize : ubCapByRepeat;
    // 向上取整到 256 字节对齐后再验证一次，确保对齐放大后仍不超 UB
    int64_t computeAlignElems = VECTOR_REPEAT_BYTES / typeSize;
    int64_t ubFactor = FloorAlign(ubCap, alignElems);
    OP_CHECK_IF(ubFactor <= 0, OP_LOGE(context, "ubFactor is 0"), return ge::GRAPH_FAILED);
    {
        int64_t alignedLen = CeilAlign(ubFactor, computeAlignElems);
        int64_t worstBytes = UB_BUFFER_COUNT * alignedLen * typeSize +
                             DOUBLE_BUFFER_NUM * alignedLen * OUTPUT_BYTES_PER_ELEM +
                             alignedLen * TMP_CAST_BYTES_PER_ELEM +
                             HETEROGENEOUS_RESERVE_BYTES;
        while ((ubFactor > alignElems) && (worstBytes > static_cast<int64_t>(ubSize))) {
            ubFactor -= alignElems;
            alignedLen = CeilAlign(ubFactor, computeAlignElems);
            worstBytes = UB_BUFFER_COUNT * alignedLen * typeSize +
                         DOUBLE_BUFFER_NUM * alignedLen * OUTPUT_BYTES_PER_ELEM +
                         alignedLen * TMP_CAST_BYTES_PER_ELEM +
                         HETEROGENEOUS_RESERVE_BYTES;
        }
        OP_CHECK_IF(worstBytes > static_cast<int64_t>(ubSize), OP_LOGE(context, "UB budget exceeded"),
                    return ge::GRAPH_FAILED);
        ubFactor = FloorAlign(ubFactor, alignElems);
        OP_CHECK_IF(ubFactor <= 0, OP_LOGE(context, "ubFactor is 0 after UB fit"), return ge::GRAPH_FAILED);
    }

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

    context->SetBlockDim(static_cast<uint32_t>(useCoreNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (isHalf) {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
