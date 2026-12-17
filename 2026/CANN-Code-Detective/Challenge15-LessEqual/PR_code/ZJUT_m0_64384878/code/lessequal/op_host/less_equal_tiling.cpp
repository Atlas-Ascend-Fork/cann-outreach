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

namespace {
constexpr int64_t CMP_ALIGN_ELEMS = 256;
constexpr uint32_t DEFAULT_BLOCK_DIM = 8U;

int64_t CalcElems(const gert::Shape& shape)
{
    return shape.GetShapeSize();
}
} // namespace

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    context->SetTilingKey(dtype == ge::DT_FLOAT16
                              ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)
                              : GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1));

    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    const int64_t total = CalcElems(x1Shape->GetStorageShape());
    OP_CHECK_IF(total < 0, OP_LOGE(context, "LessEqual: element count overflow"),
                return ge::GRAPH_FAILED);

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    if (total == 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = CMP_ALIGN_ELEMS;
        tiling->ubFactor = CMP_ALIGN_ELEMS;
        context->SetBlockDim(1U);
    } else {
        int64_t coreNum = DEFAULT_BLOCK_DIM;
        auto* platformInfo = context->GetPlatformInfo();
        if (platformInfo != nullptr) {
            platform_ascendc::PlatformAscendC platform(platformInfo);
            coreNum = platform.GetCoreNumAiv();
        }
        if (coreNum <= 0) {
            coreNum = DEFAULT_BLOCK_DIM;
        }
        const int64_t blockFactor = ((total + coreNum - 1) / coreNum + CMP_ALIGN_ELEMS - 1)
                                    / CMP_ALIGN_ELEMS * CMP_ALIGN_ELEMS;
        tiling->totalNum = total;
        tiling->blockFactor = blockFactor;
        tiling->ubFactor = blockFactor;
        context->SetBlockDim(static_cast<uint32_t>((total + blockFactor - 1) / blockFactor));
    }

    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0U;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
