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


static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
{
    // 1. 根据 dtype 选择 Kernel 模板实例
    auto inputDesc = context->GetInputDesc(0);
    uint32_t DT_X = static_cast<uint32_t>(inputDesc->GetDataType());
    ASCENDC_TPL_SEL_PARAM(context, DT_X);

    // 2. 读取必选属性 negative_slope
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const float* slope = attrs->GetAttrPointer<float>(0);
    if (slope == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 3. 计算输入总元素数并填写 TilingData
    auto* tiling = context->GetTilingData<LeakyreluTilingData>();
    const auto* xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(xShape->GetStorageShape().GetDim(i));
    }
    tiling->totalLength = totalLength;
    tiling->tileNum = 8;
    tiling->negativeSlope = *slope;

    // 4. 启动核数及 Workspace
    context->SetBlockDim(8);
    size_t* workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LeakyreluCompileInfo {};

IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);

} // namespace optiling
