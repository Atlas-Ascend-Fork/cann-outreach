/**
 * gcd123.cpp
 * Gcd123 算子 Host 侧注册实现：
 *  - 2 输入（self、other），1 输出（out）；
 *  - 数据类型 float16，数据格式 ND；
 *  - 输入 Shape 为 4 维 [N4, N3, N2, N1] 且满足 Broadcast 关系，
 *    out 的 Shape 为两输入 Broadcast 后的 Shape（由 InferShape 推导）。
 */
#include <algorithm>

#include "register/op_def_registry.h"
#include "register/op_registry.h"
#include "gcd123_tiling.h"

namespace ge {

// 广播推导输出 Shape：逐维取 max，且两输入逐维相等或有一方为 1
static ge::graphStatus Gcd123InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (selfShape->GetDimNum() != optiling::GCD123_DIM_NUM ||
        otherShape->GetDimNum() != optiling::GCD123_DIM_NUM) {
        return ge::GRAPH_FAILED;
    }

    outShape->SetDimNum(optiling::GCD123_DIM_NUM);
    for (uint32_t i = 0; i < optiling::GCD123_DIM_NUM; ++i) {
        const int64_t a = selfShape->GetDim(i);
        const int64_t b = otherShape->GetDim(i);
        if (a != b && a != 1 && b != 1) {
            // 不满足 Broadcast 关系
            return ge::GRAPH_FAILED;
        }
        outShape->SetDim(i, std::max<int64_t>(a, b));
    }
    return ge::GRAPH_SUCCESS;
}

// 输入均为 float16，输出保持 float16
static ge::graphStatus Gcd123InferDataType(gert::InferDataTypeContext *context)
{
    const ge::DataType selfType = context->GetInputDataType(0);
    const ge::DataType otherType = context->GetInputDataType(1);
    if (selfType != ge::DT_FLOAT16 || otherType != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class Gcd123Op : public OpDef {
public:
    explicit Gcd123Op(const char *name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_INFO_ADD(gcd123, Gcd123Op);
REGISTER_INFER_SHAPE(gcd123, ge::Gcd123InferShape);
REGISTER_INFER_DATATYPE(gcd123, ge::Gcd123InferDataType);

} // namespace ops
