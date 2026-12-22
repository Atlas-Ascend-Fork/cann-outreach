/*!
 * \file leakyrelu_tiling.cpp
 * \brief Leakyrelu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"

namespace optiling {

const uint32_t TILE_NUM = 8;   // 单核内分块数，与 kernel UT 的 tilingData->tileNum 一致
const uint32_t BLOCK_DIM = 8;  // 启动核数

static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
{
    // 1. 获取输入 dtype，按模板参数选择 tilingKey（float -> float 实例，float16 -> float16 实例）
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    // 2. 读取属性 negative_slope（float，必选），后续经 tilingData 下发到 kernel 侧
    float negativeSlope = 0.01f;  // 与 torch.nn.functional.leaky_relu 默认值一致
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* slopePtr = attrs->GetAttrPointer<float>(0);
        if (slopePtr != nullptr) {
            negativeSlope = *slopePtr;
        }
    }

    // 3. 输入 shape 逐维相乘得到总元素数
    LeakyreluTilingData* tiling = context->GetTilingData<LeakyreluTilingData>();
    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (tiling == nullptr || xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int32_t dataSize = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        dataSize *= xShape->GetStorageShape().GetDim(i);
    }
    tiling->totalLength = static_cast<uint32_t>(dataSize);
    tiling->tileNum = TILE_NUM;
    tiling->negativeSlope = negativeSlope;
    context->GetRawTilingData()->SetDataSize(sizeof(LeakyreluTilingData));

    // 4. 配置启动核数与 workspace 大小
    context->SetBlockDim(BLOCK_DIM);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LeakyreluCompileInfo {};

IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);

} // namespace optiling
