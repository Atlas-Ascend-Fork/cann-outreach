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
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_ALIGN_BYTES = 256;
constexpr uint64_t UB_RESERVED_BYTES = 16 * 1024;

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

static int64_t GetDataTypeSize(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT:
        case ge::DT_INT32:
            return 4;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return 2;
        case ge::DT_INT8:
        case ge::DT_BOOL:
            return 1;
        default:
            return 0;
    }
}

static int64_t GetUbBytesPerElem(ge::DataType dtype)
{
    // UB 占用 = 输入双缓冲(2 队列 * 2 buffer) + 输出双缓冲 + 掩码/常量/选择/转换临时 buffer
    switch (dtype) {
        case ge::DT_FLOAT:
            return 25;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return 17;
        case ge::DT_INT32:
            return 29;
        case ge::DT_INT8:
            return 17;
        default:
            return 0;
    }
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

    const gert::StorageShape* x1StorageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1StorageShape);
    const gert::Shape& inShape = EnsureNotScalar(x1StorageShape->GetOriginShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < inShape.GetDimNum(); ++i) {
        int64_t dim = inShape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "input shape has negative dim"), return ge::GRAPH_FAILED);
        totalNum *= dim;
        if (totalNum == 0) {
            break;
        }
    }

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = GetDataTypeSize(dtype);
    OP_CHECK_IF(
        typeSize == 0, OP_LOGE(context, "unsupported input dtype %d", static_cast<int32_t>(dtype)),
        return ge::GRAPH_FAILED);
    int64_t ubBytesPerElem = GetUbBytesPerElem(dtype);
    OP_CHECK_IF(
        ubBytesPerElem == 0, OP_LOGE(context, "unsupported input dtype %d", static_cast<int32_t>(dtype)),
        return ge::GRAPH_FAILED);

    uint64_t tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
    } else if (dtype == ge::DT_INT32) {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_2);
    } else if (dtype == ge::DT_INT8) {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_3);
    } else {
        OP_LOGE(context, "unsupported input dtype %d", static_cast<int32_t>(dtype));
        return ge::GRAPH_FAILED;
    }

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    if (totalNum <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    int64_t alignElems = UB_ALIGN_BYTES / typeSize;
    int64_t blockDim = coreNum;
    int64_t minBlockDim = CeilDiv(totalNum, alignElems);
    if (blockDim > minBlockDim) {
        blockDim = minBlockDim;
    }
    if (blockDim < 1) {
        blockDim = 1;
    }

    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blockDim), alignElems);
    uint64_t availUb = ubSize;
    if (availUb > UB_RESERVED_BYTES) {
        availUb -= UB_RESERVED_BYTES;
    } else {
        availUb = availUb / 2;
    }
    int64_t ubFactor = FloorAlign(static_cast<int64_t>(availUb / static_cast<uint64_t>(ubBytesPerElem)), alignElems);
    if (ubFactor < alignElems) {
        ubFactor = alignElems;
    }
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }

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
