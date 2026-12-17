/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

namespace {
constexpr int64_t DEFAULT_BLOCK_DIM = 8;

int64_t CalcElems(const gert::Shape& shape)
{
    return shape.GetShapeSize();
}
} // namespace

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    context->SetTilingKey(dtype == ge::DT_FLOAT16
                              ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
                              : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1));

    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 标量属性 value（必选，缺省 1.0）
    float value = 1.0f;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* valuePtr = attrs->GetAttrPointer<float>(0);
        if (valuePtr != nullptr) {
            value = *valuePtr;
        }
    }
    tiling->value = value;

    const gert::StorageShape* shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    const int64_t total = CalcElems(shape->GetStorageShape());
    OP_CHECK_IF(total < 0, OP_LOGE(context, "Addcmul: element count overflow"),
                return ge::GRAPH_FAILED);

    const int64_t alignElems = 32 / static_cast<int64_t>(sizeof(float));
    if (total == 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = alignElems;
        tiling->ubFactor = alignElems;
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
        int64_t blockFactor = (total + coreNum - 1) / coreNum;
        blockFactor = (blockFactor + alignElems - 1) / alignElems * alignElems;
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

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
