/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual tiling 实现（y = x1 <= x2，输出 bool）
 *
 * 切分策略：
 *   1. 先按可用 AIV 核数把 totalNum 均分，得到 blockFactor（元素数，256 对齐）；
 *   2. 再按 UB 预算给每个 tile 求上界 ubFactor，取 blockFactor 与上界中的较小者；
 *   3. blockDim 取实际需要的核数，避免空核启动。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;

constexpr uint64_t WORKSPACE_SIZE = 0U;
constexpr int64_t FP32_BYTES = 4;
constexpr int64_t FP16_BYTES = 2;
constexpr int64_t QUEUE_DEPTH = 2;        // 双缓冲
constexpr int64_t INPUT_QUEUE_NUM = 2;    // x1 / x2 两路输入
constexpr int64_t UB_RESERVED_BYTES = 1024;
constexpr int64_t CMP_ELEM_ALIGN = 256;   // Compare / Select 的元素对齐粒度
constexpr int64_t MASK_BYTES = 1;         // 掩码按 1B/元素保守预留
constexpr int64_t ZERO_BYTES = 1;         // 假值向量
constexpr int64_t ONE_BYTES = 1;          // 真值向量

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& aivNum)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    aivNum = ascendPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aivNum <= 0, OP_LOGE(context, "invalid aiv core num"), return ge::GRAPH_FAILED);
    ascendPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "invalid ub size"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

static int64_t CountElements(const gert::Shape& shape)
{
    int64_t count = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        count *= shape.GetDim(i);
    }
    return count;
}

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t aivNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, aivNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "get platform info failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "set workspace size failed"), return ge::GRAPH_FAILED);

    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    const gert::StorageShape* x2Shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Shape);

    const int64_t totalNum = CountElements(x1Shape->GetStorageShape());
    const int64_t x2Num = CountElements(x2Shape->GetStorageShape());
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "empty input"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        totalNum != x2Num,
        OP_LOGE(context, "x1/x2 element count mismatch: %ld vs %ld", totalNum, x2Num),
        return ge::GRAPH_FAILED);

    auto x1Desc = context->GetInputDesc(0);
    auto x2Desc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Desc);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Desc);
    const ge::DataType dataType = x1Desc->GetDataType();
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
        OP_LOGE(context, "LessEqual only accepts float32/float16"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        x2Desc->GetDataType() != dataType,
        OP_LOGE(context, "x1/x2 dtype mismatch"), return ge::GRAPH_FAILED);

    const int64_t elemBytes = (dataType == ge::DT_FLOAT16) ? FP16_BYTES : FP32_BYTES;

    // 每个元素的 UB 占用：
    //   输入 2 路 x 双缓冲 x sizeof(T) + 输出双缓冲 x 1B + 掩码 1B + 真值 1B + 假值 1B
    const int64_t bytesPerElem =
        INPUT_QUEUE_NUM * QUEUE_DEPTH * elemBytes + QUEUE_DEPTH + MASK_BYTES + ZERO_BYTES + ONE_BYTES;

    int64_t ubBudget = static_cast<int64_t>(ubSize);
    ubBudget = (ubBudget > UB_RESERVED_BYTES) ? (ubBudget - UB_RESERVED_BYTES) : ubBudget;
    int64_t ubMax = (ubBudget / bytesPerElem / CMP_ELEM_ALIGN) * CMP_ELEM_ALIGN;
    OP_CHECK_IF(
        ubMax < CMP_ELEM_ALIGN,
        OP_LOGE(context, "ub size too small for LessEqual"), return ge::GRAPH_FAILED);

    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, aivNum), CMP_ELEM_ALIGN);
    int64_t blockDim = CeilDiv(totalNum, blockFactor);
    const int64_t ubFactor = (blockFactor < ubMax) ? blockFactor : ubMax;

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->GetRawTilingData()->SetDataSize(sizeof(LessEqualTilingData));

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    if (dataType == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0));
    } else {
        context->SetTilingKey(GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual)
    .Tiling(LessEqualTilingFunc)
    .TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
