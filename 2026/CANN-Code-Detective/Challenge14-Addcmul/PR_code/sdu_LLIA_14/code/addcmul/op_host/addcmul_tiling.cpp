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

constexpr uint32_t TILE_NUM = 8;
constexpr int64_t MAX_BLOCK_DIM = 8;

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    auto* inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    float value = 1.0f;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* p = attrs->GetAttrPointer<float>(0);
        if (p != nullptr) {
            value = *p;
        }
    }
    tiling->value = value;

    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); ++i) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }
    tiling->totalLength = static_cast<uint32_t>(totalLength);
    tiling->tileNum = TILE_NUM;

    int64_t coreNum = MAX_BLOCK_DIM;
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
        int64_t c = ascendcPlatform.GetCoreNumAiv();
        if (c > 0) {
            coreNum = c < MAX_BLOCK_DIM ? c : MAX_BLOCK_DIM;
        }
    }
    if (totalLength > 0 && coreNum > totalLength) {
        coreNum = totalLength;
    }
    context->SetBlockDim(static_cast<uint32_t>(coreNum > 0 ? coreNum : 1));

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
