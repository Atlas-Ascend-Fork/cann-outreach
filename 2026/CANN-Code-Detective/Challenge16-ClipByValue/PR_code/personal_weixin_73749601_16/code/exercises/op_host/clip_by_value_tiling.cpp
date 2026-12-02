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
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;  // 每个核至少处理的元素数量，控制块数上限，降低块调度开销
// UB 预算（按 float32 最大元素估算，元素字节）：
//   x / clip_value_min / clip_value_max 三条双缓冲输入队列 + y 一条双缓冲输出队列（输出复用为中间结果，无 TBuf）
constexpr int64_t UB_COST_PER_ELEM = 3 * 2 * 4 + 1 * 2 * 4;  // = 32B
constexpr int64_t UB_TMP_RESERVE = 2;         // 预留一半 UB 供高阶 API 内部临时空间使用
constexpr int64_t MAX_UB_CHUNK = 4096;        // 单次 UB 计算分块上限
constexpr int64_t ALIGN_ELEMS = 256;          // 逐元素计算分块对齐粒度（兼容 Duplicate 广播整块）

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

    // 获取输入 dtype，按模板参数选择 tilingKey（float -> float 实例，float16 -> float16 实例）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    // 输入 shape 各维相乘得到总元素数量（三个输入同形状，以 x 为准）
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape shape = EnsureNotScalar(xShape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        totalNum *= shape.GetDim(i);
    }
    tiling->totalNum = totalNum;

    // 裁剪边界输入的元素个数（元素个数 <= 1 时按标量广播语义处理）
    const gert::StorageShape* minShape = context->GetInputShape(1);
    const gert::StorageShape* maxShape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, minShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxShape);
    int64_t minNum = 1;
    const gert::Shape minShapeDims = EnsureNotScalar(minShape->GetStorageShape());
    for (size_t i = 0; i < minShapeDims.GetDimNum(); i++) {
        minNum *= minShapeDims.GetDim(i);
    }
    int64_t maxNum = 1;
    const gert::Shape maxShapeDims = EnsureNotScalar(maxShape->GetStorageShape());
    for (size_t i = 0; i < maxShapeDims.GetDimNum(); i++) {
        maxNum *= maxShapeDims.GetDim(i);
    }
    tiling->minIsScalar = (minNum <= 1) ? 1 : 0;
    tiling->maxIsScalar = (maxNum <= 1) ? 1 : 0;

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
        // 三条双缓冲输入队列 + 一条双缓冲输出队列预算，预留一半 UB
        int64_t maxUbElem = static_cast<int64_t>(ubSize) / (UB_TMP_RESERVE * UB_COST_PER_ELEM);
        int64_t ubFactor = blockFactor < maxUbElem ? blockFactor : maxUbElem;
        ubFactor = ubFactor < MAX_UB_CHUNK ? ubFactor : MAX_UB_CHUNK;
        // 对齐到 256 元素粒度（兼容非 32 整倍数维度与 Duplicate 广播整块）
        tiling->ubFactor = CeilAlign(ubFactor, ALIGN_ELEMS);
        // 配置启动核数（按实际需要的核数）
        context->SetBlockDim(static_cast<uint32_t>(CeilDiv(totalNum, blockFactor)));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
