/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;              // float32 字节数
constexpr int64_t HALF_TYPE_SIZE = 2;         // float16/bfloat16 字节数
constexpr int64_t UB_BLOCK_BYTES = 32;        // Vector 数据块大小（字节）
constexpr int64_t UB_BUFFER_COUNT = 8;        // 3 输入 + 1 输出队列各双缓冲，共 8 个 UB buffer
constexpr int64_t GRAN_ELEMENTS = 256;        // 核间/tile 对齐粒度（256 元素：fp32=1KB/fp16=512B，天然 256B 对齐）
// 性能旋钮（变体扫描用）：
//   WORKLOAD_PER_CORE：每核最小工作量；小数据算子的每核固定开销+核间 skew 大于并行收益，取大值走少核深流水
//   TILE_ELEMENTS：单循环 UB tile；0 表示取 UB 容量上限（最深流水），否则固定 tile 多循环
constexpr int64_t WORKLOAD_PER_CORE = 8192;
constexpr int64_t TILE_ELEMENTS = 4096;
constexpr int64_t VECTOR_REPEAT_BYTES = 256;  // 单次向量 repeat 的数据量（字节）
constexpr int64_t MAX_REPEAT_TIMES = 255;     // 单条向量指令最大 repeat 次数
constexpr int64_t UB_RESERVED_BYTES = 256;    // UB 预留余量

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

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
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

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    // 总元素数：输入 shape 逐维相乘（标量按 {1} 处理，三输入同 shape 逐元素计算）
    const gert::Shape xShape = EnsureNotScalar(inputShape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < xShape.GetDimNum(); i++) {
        totalNum *= xShape.GetDim(i);
    }

    // 数据类型字节数：float16/bfloat16 为 2 字节，float32 为 4 字节
    ge::DataType dataType = inputDesc->GetDataType();
    bool isHalf = (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16);
    int64_t typeSize = isHalf ? HALF_TYPE_SIZE : TYPE_SIZE;
    int64_t alignElems = UB_BLOCK_BYTES / typeSize;

    // UB 容量上限：8 buffer 精确值(8*ts)外加高阶 API scratch 裕量，取 skytosky 档 40B/24B 每元素
    int64_t ubUsable = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
    OP_CHECK_IF(ubUsable <= 0, OP_LOGE(context, "ubSize too small"), return ge::GRAPH_FAILED);
    int64_t bytesPerElem = isHalf ? 24 : 40;
    int64_t ubCapBySize = ubUsable / bytesPerElem;
    int64_t ubCapByRepeat = MAX_REPEAT_TIMES * VECTOR_REPEAT_BYTES / typeSize;
    int64_t ubCap = (ubCapBySize < ubCapByRepeat) ? ubCapBySize : ubCapByRepeat;
    OP_CHECK_IF(ubCap <= 0, OP_LOGE(context, "ubCap is 0"), return ge::GRAPH_FAILED);

    // 少核深流水：小数据算子的每核固定开销（4 队列 InitBuffer/标志同步）与核间 skew
    // 大于多核并行收益；DMA 延迟靠循环深度隐藏，tile 越大每字节摊越薄
    int64_t cores = CeilDiv(totalNum, WORKLOAD_PER_CORE);
    cores = (cores > coreNum) ? coreNum : cores;
    cores = (cores < 1) ? 1 : cores;
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, cores), GRAN_ELEMENTS);
    int64_t useCoreNum = (blockFactor > 0) ? CeilDiv(totalNum, blockFactor) : 1;
    int64_t ubFactor;
    if (TILE_ELEMENTS == 0) {
        ubFactor = (ubCap > blockFactor) ? blockFactor : FloorAlign(ubCap, GRAN_ELEMENTS);
    } else {
        ubFactor = (TILE_ELEMENTS > blockFactor) ? blockFactor : TILE_ELEMENTS;
    }
    if (ubFactor <= 0) {
        ubFactor = GRAN_ELEMENTS;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(useCoreNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (isHalf) {
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
