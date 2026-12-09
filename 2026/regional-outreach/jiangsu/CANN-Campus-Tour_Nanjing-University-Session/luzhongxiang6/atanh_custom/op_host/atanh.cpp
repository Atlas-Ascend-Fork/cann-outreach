/*
 * atanh 算子 Host 侧实现（AscendC 框架）
 * - 输入/输出: 各 1 个, float16, ND, 4 维 [N4, N3, N2, N1]
 * - 计算: y = atanh(x)
 */

#include "op_host/atanh_tiling.h"

#include "register/op_def.h"
#include "tiling/tiling_api.h"
#include "log/log.h"

using namespace ge;

namespace optiling {

static ge::graphStatus AtanhTilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK((xShape->GetDimNum() == 4),
             VECTOR_INNER_ERR_REPORT(opHostName(), "input x must be 4-dim [N4, N3, N2, N1]"),
             return ge::GRAPH_FAILED);

    uint64_t totalLength = 1;
    for (size_t i = 0; i < xShape->GetDimNum(); i++) {
        totalLength *= static_cast<uint64_t>(xShape->GetDim(i));
    }
    OP_CHECK((totalLength > 0),
             VECTOR_INNER_ERR_REPORT(opHostName(), "empty tensor is not supported"),
             return ge::GRAPH_FAILED);

    uint32_t coreNum = context->GetComputeNodeInfo().GetCoreNum();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    if (coreNum > totalLength) {
        coreNum = static_cast<uint32_t>(totalLength);
    }

    // 每个核处理的元素数
    uint32_t blockLength = static_cast<uint32_t>((totalLength + coreNum - 1) / coreNum);
    // 单次循环处理的元素数（超过 16K 时切分）
    uint32_t tileLength = blockLength;
    if (tileLength > 16384) {
        tileLength = 16384;
    }

    AtanhTilingData tiling;
    tiling.set_totalLength(static_cast<uint32_t>(totalLength));
    tiling.set_tileLength(tileLength);
    tiling.SaveToBuffer(context->GetRawTilingDataPointer(), context->GetRawTilingDataSizeInBytes());
    context->SetRawTilingDataSize(tiling.GetDataSize());

    context->SetTilingKey(1);
    context->SetBlockDim(coreNum);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShapeForAtanh(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK((xShape->GetDimNum() == 4),
             VECTOR_INNER_ERR_REPORT(opHostName(), "input x must be 4-dim [N4, N3, N2, N1]"),
             return GRAPH_FAILED);

    gert::Shape *yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    *yShape = *xShape;  // 输出 shape 与输入一致
    return GRAPH_SUCCESS;
}

static graphStatus InferDataTypeForAtanh(gert::InferDataTypeContext *context)
{
    const ge::DataType xDtype = context->GetInputDataType(0);
    OP_CHECK((xDtype == ge::DT_FLOAT16),
             VECTOR_INNER_ERR_REPORT(opHostName(), "input dtype must be float16"),
             return GRAPH_FAILED);
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class Atanh : public OpDef {
public:
    explicit Atanh(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShapeForAtanh)
            .SetInferDataType(ge::InferDataTypeForAtanh);
        this->AICore().SetTiling(optiling::AtanhTilingFunc);
    }
};

OP_ADD(Atanh);

}  // namespace ops
