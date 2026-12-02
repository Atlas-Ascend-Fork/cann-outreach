/*!
 * file: op_host/addcmul_tiling.cpp
 * brief: Addcmul 算子 Tiling 实现（三输入 + 标量属性 value）
 */

#include "register/op_def_registry.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

namespace {
constexpr uint32_t CORE_NUM = 8;   // 启动核数
constexpr uint32_t TILE_NUM = 1;   // 核内分块数：一次搬完整段，减少搬移与同步开销
} // namespace

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    auto inputDesc = context->GetInputDesc(0);
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    if (tiling == nullptr || inputDesc == nullptr || inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 1. dtype 决定 tilingKey（0 -> float，1 -> half）
    const ge::DataType dtype = inputDesc->GetDataType();
    const uint64_t tilingKey = (dtype == ge::DT_FLOAT16)
                                   ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1)
                                   : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0);

    // 2. 输入总元素数（ND 逐维相乘）
    int64_t totalLength = 1;
    const gert::Shape& shape = inputShape->GetStorageShape();
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        totalLength *= shape.GetDim(i);
    }
    if (totalLength <= 0) {
        return ge::GRAPH_FAILED;
    }

    // 3. 下发 tiling 数据
    tiling->totalLength = static_cast<uint32_t>(totalLength);
    tiling->tileNum = TILE_NUM;
    const float* value = context->GetAttrs()->GetAttrPointer<float>(0);
    tiling->value = (value != nullptr) ? *value : 1.0f;

    context->SetBlockDim(CORE_NUM);
    context->SetTilingKey(tilingKey);

    // 4. 无需额外 workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
