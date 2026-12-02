#include "register/op_def_registry.h"

#include "../op_kernel/gcd123_tiling.h"

namespace {

// 将任意输入 Shape 右对齐补 1 至 4 维 [N4, N3, N2, N1]
void PadShape(const gert::Shape &in, uint32_t (&dims)[GCD123_SHAPE_DIM_NUM])
{
    for (uint32_t i = 0; i < GCD123_SHAPE_DIM_NUM; ++i) {
        dims[i] = 1;
    }
    int64_t dimNum = static_cast<int64_t>(in.GetDimNum());
    for (uint32_t i = 0; i < GCD123_SHAPE_DIM_NUM; ++i) {
        int64_t idx = dimNum - 1 - static_cast<int64_t>(i);
        if (idx < 0) {
            break;
        }
        dims[GCD123_SHAPE_DIM_NUM - 1 - i] = static_cast<uint32_t>(in.GetDim(idx));
    }
}

// 计算行主序元素步长；dim==1 的维步长不参与广播定位（定位时对维度取模归零）
void CalcStrides(const uint32_t (&dims)[GCD123_SHAPE_DIM_NUM], uint64_t (&strides)[GCD123_SHAPE_DIM_NUM])
{
    uint64_t stride = 1;
    for (int32_t i = static_cast<int32_t>(GCD123_SHAPE_DIM_NUM) - 1; i >= 0; --i) {
        strides[i] = stride;
        stride *= dims[i];
    }
}

} // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    uint32_t selfDims[GCD123_SHAPE_DIM_NUM];
    uint32_t otherDims[GCD123_SHAPE_DIM_NUM];
    uint32_t outDims[GCD123_SHAPE_DIM_NUM];
    PadShape(context->GetInputShape(0)->GetOriginShape(), selfDims);
    PadShape(context->GetInputShape(1)->GetOriginShape(), otherDims);

    uint64_t totalLength = 1;
    for (uint32_t i = 0; i < GCD123_SHAPE_DIM_NUM; ++i) {
        // 逐维校验 Broadcast 合法性：两维相等，或其中一维为 1
        if (selfDims[i] != otherDims[i] && selfDims[i] != 1 && otherDims[i] != 1) {
            return ge::GRAPH_FAILED;
        }
        outDims[i] = selfDims[i] == 1 ? otherDims[i] : selfDims[i];
        totalLength *= outDims[i];
    }

    Gcd123TilingData *tiling = context->GetTilingData<Gcd123TilingData>();
    tiling->totalLength = totalLength;
    uint64_t stride = 1;
    for (int32_t i = static_cast<int32_t>(GCD123_SHAPE_DIM_NUM) - 1; i >= 0; --i) {
        tiling->outStrides[i] = stride;
        stride *= outDims[i];
    }
    CalcStrides(selfDims, tiling->selfStrides);
    CalcStrides(otherDims, tiling->otherStrides);
    for (uint32_t i = 0; i < GCD123_SHAPE_DIM_NUM; ++i) {
        tiling->selfDims[i] = selfDims[i];
        tiling->otherDims[i] = otherDims[i];
    }

    context->SetBlockDim(8); // 使用的 AI Core 数，可按产品形态调整

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    uint32_t selfDims[GCD123_SHAPE_DIM_NUM];
    uint32_t otherDims[GCD123_SHAPE_DIM_NUM];
    PadShape(context->GetInputShape(0)->GetOriginShape(), selfDims);
    PadShape(context->GetInputShape(1)->GetOriginShape(), otherDims);

    gert::Shape *outShape = context->GetOutputShape(0);
    outShape->SetDimNum(GCD123_SHAPE_DIM_NUM);
    for (uint32_t i = 0; i < GCD123_SHAPE_DIM_NUM; ++i) {
        if (selfDims[i] != otherDims[i] && selfDims[i] != 1 && otherDims[i] != 1) {
            return GRAPH_FAILED;
        }
        outShape->SetDim(i, selfDims[i] == 1 ? otherDims[i] : selfDims[i]);
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b"); // 请与 build.sh/CMake 中 ASCEND_SOC_SERIES 保持一致
    }
};

OP_ADD(Gcd123);

} // namespace ops
