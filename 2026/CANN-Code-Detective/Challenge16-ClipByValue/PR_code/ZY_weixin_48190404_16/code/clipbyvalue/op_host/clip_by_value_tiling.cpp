/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue 算子 Tiling（草稿）
 */

#include <algorithm>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t VEC_BYTES = 256; // Min/Max 连续接口按 256B 对齐生效
constexpr int64_t INPUT_NUM = 3;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& s)
{
    return (s.GetDimNum() == 0) ? g_vec_1_shape : s;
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

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = WS_SYS_SIZE;

    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const bool isHalf = inputDesc->GetDataType() == ge::DT_FLOAT16;
    const int64_t typeSize = isHalf ? 2 : TYPE_SIZE;
    const int64_t alignElems = VEC_BYTES / typeSize;

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const int64_t totalLength = GetElementNum(xShape->GetStorageShape());
    OP_CHECK_IF(totalLength < 0, OP_LOGE(context, "invalid shape"), return ge::GRAPH_FAILED);

    // 三路输入等元素数（逐元素裁剪，不支持需要真正广播的场景）
    for (size_t i = 1; i < INPUT_NUM; ++i) {
        const gert::StorageShape* other = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, other);
        OP_CHECK_IF(GetElementNum(other->GetStorageShape()) != totalLength,
                    OP_LOGE(context, "input element count mismatch"), return ge::GRAPH_FAILED);
    }

    // 多核切分
    const int64_t splitNum = (totalLength > 0) ? totalLength : 1;
    int64_t usedCoreNum = std::min(coreNum, std::max<int64_t>(1, CeilDiv(splitNum, MIN_SPLIT_THRESHOLD)));
    int64_t blockFactor = CeilAlign(CeilDiv(splitNum, usedCoreNum), alignElems);
    if (blockFactor < alignElems) {
        blockFactor = alignElems;
    }
    usedCoreNum = std::min(coreNum, std::max<int64_t>(1, CeilDiv(splitNum, blockFactor)));

    // UB：3 路输入 + 1 路输出，各 2 块双缓冲
    const int64_t bytesPerElem = INPUT_NUM * 2 * typeSize + 1 * 2 * typeSize;
    int64_t ubCapacity = FloorAlign(static_cast<int64_t>(ubSize) / bytesPerElem, alignElems);
    if (ubCapacity < alignElems) {
        ubCapacity = alignElems;
    }
    const int64_t ubFactor = std::min(blockFactor, ubCapacity);

    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalLength;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    auto* raw = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, raw);
    raw->SetDataSize(sizeof(ClipByValueTilingData));

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    context->SetTilingKey(isHalf ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0)
                                 : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
