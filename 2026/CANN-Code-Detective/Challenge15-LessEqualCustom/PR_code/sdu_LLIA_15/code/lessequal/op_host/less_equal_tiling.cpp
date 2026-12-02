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

constexpr uint32_t TILE_NUM = 8;
constexpr int64_t MAX_BLOCK_DIM = 8;

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    auto* inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 按模板参数（DT_X datatype）选择 tilingKey
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    const gert::StorageShape* x2Shape = context->GetInputShape(1);
    if (x1Shape == nullptr || x2Shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // kernel 用 x1 的长度读取 x2，必须保证两者 shape 一致，防止短 x2 越界
    const gert::Shape& x1Storage = x1Shape->GetStorageShape();
    const gert::Shape& x2Storage = x2Shape->GetStorageShape();
    if (x1Storage.GetDimNum() != x2Storage.GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < x1Storage.GetDimNum(); ++i) {
        if (x1Storage.GetDim(i) != x2Storage.GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    int64_t totalLength = 1;
    for (size_t i = 0; i < x1Storage.GetDimNum(); ++i) {
        totalLength *= x1Storage.GetDim(i);
    }
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 配置启动核数（最多 8）
    auto platformInfo = context->GetPlatformInfo();
    int64_t coreNum = MAX_BLOCK_DIM;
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

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
