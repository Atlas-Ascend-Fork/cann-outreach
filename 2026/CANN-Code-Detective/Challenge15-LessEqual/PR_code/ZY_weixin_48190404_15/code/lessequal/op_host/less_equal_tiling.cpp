/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include <algorithm>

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
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t BLOCK_BYTES = 32;
constexpr int64_t VEC_BYTES = 256; // Compare/Select 前 n 个接口要求 count 覆盖 256B 对齐
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t INPUT_NUM = 2;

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

static int64_t GetElementNum(const gert::Shape& shape)
{
    const gert::Shape in = EnsureNotScalar(shape);
    int64_t num = 1;
    for (size_t i = 0; i < in.GetDimNum(); ++i) {
        num *= in.GetDim(i);
    }
    return num;
}

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const bool isHalf = (inputDesc->GetDataType() == ge::DT_FLOAT16 ||
                         inputDesc->GetDataType() == ge::DT_BF16);
    const int64_t typeSize = isHalf ? 2 : TYPE_SIZE;
    // Compare/Select 的 count 需按 256B 对齐：float=64 元素，half=128 元素
    const int64_t alignElems = VEC_BYTES / typeSize;

    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    const int64_t totalNum = GetElementNum(x1Shape->GetStorageShape());
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "invalid input shape"), return ge::GRAPH_FAILED);

    // 本题两路输入同 shape，逐元素对应
    const gert::StorageShape* x2Shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Shape);
    OP_CHECK_IF(GetElementNum(x2Shape->GetStorageShape()) != totalNum,
                OP_LOGE(context, "input element count mismatch"), return ge::GRAPH_FAILED);

    // 多核切分：每核至少 MIN_SPLIT_THRESHOLD 个元素，块长按 256B 对齐
    const int64_t splitNum = (totalNum > 0) ? totalNum : 1;
    int64_t usedCoreNum = std::min(coreNum, std::max<int64_t>(1, CeilDiv(splitNum, MIN_SPLIT_THRESHOLD)));
    int64_t blockFactor = CeilAlign(CeilDiv(splitNum, usedCoreNum), alignElems);
    if (blockFactor < alignElems) {
        blockFactor = alignElems;
    }
    usedCoreNum = std::min(coreNum, std::max<int64_t>(1, CeilDiv(splitNum, blockFactor)));

    // UB 预算：2 路输入双缓冲 + mask + ones/select + half 中转（float）+ bool 输出双缓冲
    const int64_t ioBytesPerElem = INPUT_NUM * BUFFER_NUM * typeSize + BUFFER_NUM;
    const int64_t calcBytesPerElem = 1 + 2 * typeSize + (isHalf ? 0 : 2);
    const int64_t bytesPerElem = ioBytesPerElem + calcBytesPerElem;
    int64_t ubCapacity = FloorAlign(static_cast<int64_t>(ubSize) / bytesPerElem, alignElems);
    if (ubCapacity < alignElems) {
        ubCapacity = alignElems;
    }
    const int64_t ubFactor = std::min(blockFactor, ubCapacity);

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    auto* rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    rawTilingData->SetDataSize(sizeof(LessEqualTilingData));

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // half -> mode 0，float -> mode 1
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
