/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Host 侧实现：算子注册、InferShape、Tiling。
 *
 * 算子：AddCustom
 * 功能：z = x + y（逐元素加法）
 * Shape：2 维 [N2, N1]，dtype：float16，format：ND
 */
#include "add_custom_tiling.h"

#include <vector>

#include "graph/utils/op_desc.h"
#include "graph/utils/type_utils.h"
#include "register/op_impl_registry.h"
#include "register/op_registry.h"
#include "register/ge_tiling_registry.h"

using namespace ge;

namespace optiling {

// 每个核一次搬运的数据块大小（元素个数），一般与 UB 大小相关
constexpr uint32_t TILE_LENGTH = 4096;
// 单个核最小处理长度
constexpr uint32_t MIN_LENGTH = 1;

static ge::graphStatus Tiling4AddCustom(gert::TilingContext *context)
{
    // 获取算子输入的 shape
    auto xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &shape = xShape->GetStorageShape();

    uint32_t totalLength = 1;
    // 二维 shape [N2, N1]，逐维相乘得到元素总数
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(shape.GetDim(i));
    }

    uint32_t tileNum = 1;
    if (totalLength > TILE_LENGTH) {
        // 向上取整，保证所有数据都能被处理
        tileNum = (totalLength + TILE_LENGTH - 1) / TILE_LENGTH;
    }

    TilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);

    context->SetBlockDim(1);
    context->SetTilingKey(0);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

// 核函数与 tiling 的绑定
IMPL_OP_OPTILING(AddCustom)
    .Tiling(Tiling4AddCustom);

} // namespace optiling

namespace ops {

static ge::graphStatus InferShape4AddCustom(gert::InferShapeContext *context)
{
    auto xShape = context->GetInputShape(0);
    auto yShape = context->GetInputShape(1);
    auto zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // z 与 x/y 广播后的 shape 一致，此处 x、y 同 shape，直接取 x 的 shape
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 注册算子：两个输入 x、y，一个输出 z，均为 float16
REG_OP(AddCustom)
    .INPUT(x, ge::DT_FLOAT16)
    .INPUT(y, ge::DT_FLOAT16)
    .OUTPUT(z, ge::DT_FLOAT16)
    .OP_END_FACTORY_REG(AddCustom)

IMPL_OP(AddCustom)
    .InferShape(InferShape4AddCustom);

} // namespace ops
