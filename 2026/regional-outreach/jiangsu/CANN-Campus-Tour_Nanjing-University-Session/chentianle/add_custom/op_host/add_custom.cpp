/**
 * add_custom 算子 Host 侧实现
 *
 * 功能：对两个 shape 为 [N2, N1]、类型为 float16、格式为 ND 的输入张量
 *       x、y 执行逐元素加法，输出 z = x + y。
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace optiling {

// 每个 tile 处理的元素个数（float16），需被 totalLength 整除
constexpr uint32_t TILE_LENGTH = 2048;
// add_custom 算子注册的 tiling key
constexpr uint32_t AddCustomTilingKey = 1;

/**
 * 计算 Tiling 数据：本工程采用单核（BlockDim = 1）顺序处理，
 * 核内再将 totalLength 按 tileLength 分片循环处理。
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;

    const gert::StorageShape *xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (int64_t dim : xShape->GetStorageShape().GetDims()) {
        totalLength *= static_cast<uint32_t>(dim);
    }

    context->SetBlockDim(1);

    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(TILE_LENGTH);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

/**
 * Shape 推导：输出 z 的 shape 与输入 x 一致
 */
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

/**
 * 算子注册：输入 x、y，输出 z，均为 float16 / ND
 */
namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({{ge::DT_FLOAT16}})
            .Format({{ge::FORMAT_ND}})
            .UnknownShapeFormat({{ge::FORMAT_ND}});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({{ge::DT_FLOAT16}})
            .Format({{ge::FORMAT_ND}})
            .UnknownShapeFormat({{ge::FORMAT_ND}});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({{ge::DT_FLOAT16}})
            .Format({{ge::FORMAT_ND}})
            .UnknownShapeFormat({{ge::FORMAT_ND}});

        this->AICore().SetTiling(optiling::AddCustomTilingKey);
    }
};

OP_ADD(AddCustom)
} // namespace ops

IMPL_OP(AddCustom).InferShape(InferShape).Tiling(optiling::TilingFunc);
