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
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;  // 每个核至少处理的元素数量，控制块数上限，降低块调度开销
// UB 预算（按 float32 最大输入估算，元素字节）：
//   输入 x1/x2 两条双缓冲队列（4B） + 输出 y 一条双缓冲队列（1B）
//   + 掩码（按 1B 保守预算，实际 bit-packed 仅 1/8B） + 真值/结果两块半域（2B×2）
constexpr int64_t UB_COST_PER_ELEM = 2 * 2 * 4 + 1 * 2 * 1 + 1 + 2 * 2;  // = 23B
constexpr int64_t UB_TMP_RESERVE = 2;         // 预留一半 UB 供低阶指令内部同步与临时空间使用
constexpr int64_t MAX_UB_CHUNK = 4096;        // 单次 UB 计算分块上限
constexpr int64_t ALIGN_ELEMS = 256;          // Compare/Select/Cast 的 256B 对齐要求（按 1 字节元素）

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

    // 获取输入 dtype，按模板参数选择 tilingKey（float -> float 实例，float16 -> float16 实例）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    uint32_t DT_X1 = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X1);

    // 输入 shape 各维相乘得到总元素数量（两输入同形状，以第一个输入为准）
    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    const gert::Shape shape = EnsureNotScalar(x1Shape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        totalNum *= shape.GetDim(i);
    }
    tiling->totalNum = totalNum;

    if (totalNum <= 0) {
        // 空张量：kernel 侧按 0 元素处理
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
    } else {
        // 每核至少 MIN_SPLIT_THRESHOLD 个元素：小输入少用核，大输入至多用满所有核
        int64_t usedCoreNum = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
        usedCoreNum = usedCoreNum < 1 ? 1 : usedCoreNum;
        usedCoreNum = usedCoreNum < coreNum ? usedCoreNum : coreNum;
        // 每个核处理的元素数量
        int64_t blockFactor = CeilDiv(totalNum, usedCoreNum);
        tiling->blockFactor = blockFactor;
        // x1/x2 双缓冲队列 + bool 输出队列（1B/元素）+ 掩码/真值/结果临时 Tensor 预算，预留一半 UB
        int64_t maxUbElem = static_cast<int64_t>(ubSize) / (UB_TMP_RESERVE * UB_COST_PER_ELEM);
        int64_t ubFactor = blockFactor < maxUbElem ? blockFactor : maxUbElem;
        ubFactor = ubFactor < MAX_UB_CHUNK ? ubFactor : MAX_UB_CHUNK;
        // 对齐到 256 元素（Compare/Select/Cast 的对齐粒度；输出 bool 为 1 字节，统一按 256 元素对齐）
        tiling->ubFactor = CeilAlign(ubFactor, ALIGN_ELEMS);
        // 配置启动核数（按实际需要的核数）
        context->SetBlockDim(static_cast<uint32_t>(CeilDiv(totalNum, blockFactor)));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
