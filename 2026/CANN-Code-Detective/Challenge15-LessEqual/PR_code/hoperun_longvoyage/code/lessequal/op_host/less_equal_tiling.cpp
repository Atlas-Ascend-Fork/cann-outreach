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
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t MIN_ELEMS_PER_CORE = 2048;
constexpr int64_t ELEM_ALIGN = 128;
constexpr int64_t MAX_UB_FACTOR = 8192;
constexpr int64_t SELECT_CONST_BYTES = 4;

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

    uint64_t tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
    int64_t typeSize = 4;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0);
        typeSize = 2;
    }

    int64_t totalNum = 0;
    auto x1ShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1ShapePtr);
    const gert::Shape& x1Shape = EnsureNotScalar(x1ShapePtr->GetStorageShape());
    totalNum = 1;
    for (size_t i = 0; i < x1Shape.GetDimNum(); ++i) {
        totalNum *= x1Shape.GetDim(i);
    }

    int64_t usedCoreNum = 1;
    int64_t blockFactor = ELEM_ALIGN;
    int64_t ubFactor = ELEM_ALIGN;
    if (totalNum > 0) {
        usedCoreNum = CeilDiv(totalNum, MIN_ELEMS_PER_CORE);
        usedCoreNum = usedCoreNum < 1 ? 1 : usedCoreNum;
        usedCoreNum = usedCoreNum > coreNum ? coreNum : usedCoreNum;
        blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), ELEM_ALIGN);
        usedCoreNum = CeilDiv(totalNum, blockFactor);

        const int64_t bytesPerElem =
            BUFFER_NUM * 2 * typeSize + BUFFER_NUM + 1 + SELECT_CONST_BYTES;
        const int64_t usableUb = static_cast<int64_t>(ubSize) * 3 / 4;
        ubFactor = FloorAlign(usableUb / bytesPerElem, ELEM_ALIGN);
        ubFactor = ubFactor < ELEM_ALIGN ? ELEM_ALIGN : ubFactor;
        ubFactor = ubFactor > MAX_UB_FACTOR ? MAX_UB_FACTOR : ubFactor;
        ubFactor = ubFactor > blockFactor ? blockFactor : ubFactor;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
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
