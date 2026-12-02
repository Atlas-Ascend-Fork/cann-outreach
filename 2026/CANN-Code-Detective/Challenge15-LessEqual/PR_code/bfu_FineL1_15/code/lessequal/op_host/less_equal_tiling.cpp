/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MAX_TILE_ELEMENTS = 2048;

static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "AIV core number is invalid"), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "UB size is zero"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static bool GetElementCount(const gert::Shape& shape, int64_t& totalNum)
{
    totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        // 本算子按静态 ND shape 做 Tiling；负维度表示动态维度，当前模板不支持。
        if (dim < 0) {
            return false;
        }
        if (dim == 0) {
            totalNum = 0;
            return true;
        }
        if (totalNum > std::numeric_limits<int64_t>::max() / dim) {
            return false;
        }
        totalNum *= dim;
    }
    return true;
}

static bool IsSameShape(const gert::Shape& lhs, const gert::Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(0));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(1));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(0));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(1));

    const gert::Shape& x1Shape = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape& x2Shape = context->GetInputShape(1)->GetOriginShape();
    OP_CHECK_IF(
        !IsSameShape(x1Shape, x2Shape),
        OP_LOGE(context, "LessEqual requires x1 and x2 to have the same shape"),
        return ge::GRAPH_FAILED);

    int64_t totalNum = 0;
    OP_CHECK_IF(
        !GetElementCount(x1Shape, totalNum),
        OP_LOGE(context, "LessEqual only supports static shapes with valid dimensions"),
        return ge::GRAPH_FAILED);

    const ge::DataType inputType = context->GetInputDesc(0)->GetDataType();
    const ge::DataType inputType2 = context->GetInputDesc(1)->GetDataType();
    OP_CHECK_IF(
        inputType != inputType2,
        OP_LOGE(context, "LessEqual requires x1 and x2 to have the same dtype"),
        return ge::GRAPH_FAILED);

    int64_t typeSize = 0;
    uint64_t tilingKey = 0;
    if (inputType == ge::DT_FLOAT16) {
        typeSize = sizeof(uint16_t);
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0);
    } else if (inputType == ge::DT_FLOAT) {
        typeSize = sizeof(float);
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
    } else {
        OP_LOGE(context, "LessEqual only supports float16 and float32 inputs");
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize failed"),
        return ge::GRAPH_FAILED);

    // Compare 每条指令处理 256B；blockFactor 对齐到一个完整 Compare 向量，
    // 同时保证输出 uint8_t 的 GM 搬运起始地址 32B 对齐。
    const int64_t compareElements = 256 / typeSize;
    int64_t blockFactor = compareElements;
    if (totalNum > 0) {
        const int64_t perCore = (totalNum + coreNum - 1) / coreNum;
        blockFactor = ((perCore + compareElements - 1) / compareElements) * compareElements;
    }

    int64_t blockDim = 1;
    if (totalNum > 0) {
        blockDim = (totalNum + blockFactor - 1) / blockFactor;
        blockDim = std::min<int64_t>(blockDim, coreNum);
    }

    // 给每个 tile 预留足够的 UB 空间。按 32B/元素保守估算，再限制最大 tile，
    // 防止不同 UB 配置下双缓冲与临时区占用过大。
    int64_t ubLimit = static_cast<int64_t>(ubSize / 32);
    ubLimit = std::min<int64_t>(ubLimit, MAX_TILE_ELEMENTS);
    ubLimit = std::max<int64_t>(ubLimit, compareElements);
    ubLimit = (ubLimit / compareElements) * compareElements;

    int64_t ubFactor = std::min<int64_t>(blockFactor, ubLimit);
    if (ubFactor <= 0) {
        ubFactor = compareElements;
    }

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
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
