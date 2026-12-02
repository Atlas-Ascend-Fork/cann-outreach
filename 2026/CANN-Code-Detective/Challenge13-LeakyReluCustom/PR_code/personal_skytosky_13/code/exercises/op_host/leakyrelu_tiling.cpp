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

#include <climits>

namespace optiling {

const uint32_t TILE_NUM = 8;  // 单核内分块数

static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
{
    // 1. 获取输入 dtype，按模板参数选择 tilingKey（float -> float 实例，float16 -> float16 实例）
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    LeakyreluTilingData* tiling = context->GetTilingData<LeakyreluTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 2. 读取属性 negative_slope（float，必选），经 tilingData 下发到 kernel 侧使用
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto attrPtr = attrs->GetAttrPointer<float>(0);
    if (attrPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->negativeSlope = *attrPtr;

    // 3. 输入 shape 逐维相乘得到总元素数：int64_t 累积并做范围校验后写入 tilingData，
    //    防止 32 位累乘截断/符号回绕导致 kernel 侧越界
    const gert::StorageShape* x_shape = context->GetInputShape(0);
    if (x_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t data_sz = 1;
    for (size_t i = 0; i < x_shape->GetStorageShape().GetDimNum(); i++) {
        data_sz *= x_shape->GetStorageShape().GetDim(i);
    }
    if (data_sz < 0 || data_sz > static_cast<int64_t>(UINT32_MAX)) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = static_cast<uint32_t>(data_sz);
    tiling->tileNum = TILE_NUM;
    tiling->reserved = 0;

    // 4. 配置启动核数与 workspace 大小
    context->SetBlockDim(8);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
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
