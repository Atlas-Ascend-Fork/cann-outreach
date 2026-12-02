#include "op_host/relu_custom_tiling.h"

#include <algorithm>

#include "register/op_def_registry.h"

using namespace ge;

namespace ops {

// shape 推导：输出 shape 与输入完全一致（[N4, N3, N2, N1]）
static ge::graphStatus ReluCustomInferShape(g::InferShapeContext* context)
{
    const g::Shape* xShape = context->GetInputShape(0);
    g::Shape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// dtype 推导：输出与输入一致（float16）
static ge::graphStatus ReluCustomInferDtype(g::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

// tiling：计算 totalLength，确定分块大小与核数
static ge::graphStatus ReluCustomTilingFunc(g::TilingContext* context)
{
    auto storageShape = context->GetInputShape(0)->GetStorageShape();
    uint32_t totalLength = storageShape.GetShapeNum() > 0
                               ? static_cast<uint32_t>(storageShape.GetTotalSize())
                               : 1U;

    ReluCustomTilingData tiling;
    tiling.totalLength = totalLength;
    // 单块最大 16K 个 half（32KB），兼顾 UB 容量与双缓冲
    tiling.tileLength = totalLength > 16384U ? 16384U : totalLength;

    // 根据元素总数选取核数（8 核起步，向下兼容）
    uint32_t blockDim = 8U;
    while (blockDim > 1U && totalLength / blockDim == 0) {
        blockDim >>= 1;
    }
    context->SetBlockDim(blockDim);
    context->SetTilingKey(1);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(sizeof(ReluCustomTilingData));
    return ge::GRAPH_SUCCESS;
}

}  // namespace ops

namespace ge {
using namespace ops;

// 注册算子：单输入 x，单输出 y，float16 + ND
class ReluCustom : public OpDef {
public:
    explicit ReluCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShapeFn(ReluCustomInferShape);
        this->SetInferDataTypeFn(ReluCustomInferDtype);
        this->AICore().SetTiling(ReluCustomTilingFunc);
    }
};

OP_ADD(ReluCustom);

}  // namespace ge
