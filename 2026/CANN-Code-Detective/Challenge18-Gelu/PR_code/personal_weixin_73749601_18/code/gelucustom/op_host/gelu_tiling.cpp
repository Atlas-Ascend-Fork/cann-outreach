/*!
 * \file gelu_tiling.cpp
 * \brief Gelu 算子 Tiling 实现
 */

#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t BUFFER_NUM = 2;   // 与 kernel 侧 Double Buffer 保持一致
constexpr int64_t QUEUE_NUM = 2;    // 输入队列 + 输出队列
// UB 预算（按 float32 最大元素估算，元素字节）：
//   输入 x 一条双缓冲队列 + 输出 y 一条双缓冲队列 + tmp 一块临时 Tensor（多项式/中间结果链）
constexpr int64_t UB_COST_PER_ELEM = QUEUE_NUM * BUFFER_NUM * TYPE_SIZE + TYPE_SIZE;  // = 20B
constexpr int64_t UB_TMP_RESERVE = 2;   // 预留一半 UB 供高阶 API 内部临时空间使用
constexpr int64_t MAX_UB_CHUNK = 4096;  // 单次 UB 计算分块上限
constexpr int64_t ALIGN_ELEMS = 256;    // 逐元素计算分块对齐粒度（覆盖 DataCopy 32B 对齐）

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

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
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

    GeluTilingData* tiling = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 1. 计算总元素数：输入 shape 各维相乘（标量按 1 个元素处理）
    const gert::Shape& inputShape = EnsureNotScalar(context->GetInputShape(0)->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < inputShape.GetDimNum(); i++) {
        totalNum *= inputShape.GetDim(i);
    }

    // 2. 对齐粒度：DataCopy 要求 32B 对齐，逐元素计算按 256 元素粒度对齐（覆盖 float16/float32 搬运约束）
    const int64_t alignNum = ALIGN_ELEMS;

    // 3. 确定使用核数：数据量过小时减少核数，保证每核至少处理 MIN_SPLIT_THRESHOLD 个元素
    int64_t usedCores = coreNum;
    if (totalNum < MIN_SPLIT_THRESHOLD * coreNum) {
        usedCores = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
    }

    // 4. 每核处理元素数，向上对齐到 alignNum，并重算实际启动核数
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, usedCores), alignNum);
    usedCores = CeilDiv(totalNum, blockFactor);

    // 5. UB 单次循环处理量：双队列 × BUFFER_NUM + tmp 临时共 UB_COST_PER_ELEM 字节/元素，
    //    预留一半 UB（UB_TMP_RESERVE），并 cap 到 MAX_UB_CHUNK
    int64_t ubFactor = FloorAlign(static_cast<int64_t>(ubSize) / (UB_TMP_RESERVE * UB_COST_PER_ELEM), alignNum);
    ubFactor = std::min(ubFactor, MAX_UB_CHUNK);
    ubFactor = std::min(ubFactor, blockFactor);

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCores));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);

} // namespace optiling
