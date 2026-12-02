#include <algorithm>
#include <cstdint>

#include "gcd123_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

constexpr uint32_t MAX_BLOCK_DIM = 8;
constexpr uint32_t TILE_NUM = 8;
constexpr size_t MAX_DIM = 4;

static void FillShapeAndStride(const gert::Shape &input, const gert::Shape &output,
                               int64_t *shape, int64_t *stride)
{
    size_t dimNum = output.GetDimNum();
    size_t inputDim = input.GetDimNum();
    size_t pad = dimNum >= inputDim ? dimNum - inputDim : 0;

    for (size_t i = 0; i < MAX_DIM; ++i) {
        shape[i] = 1;
        stride[i] = 0;
    }

    for (size_t i = 0; i < dimNum; ++i) {
        if (i >= pad) {
            shape[i] = input.GetDim(i - pad);
        }
    }

    for (size_t i = 0; i < dimNum; ++i) {
        int64_t s = 1;
        for (size_t j = i + 1; j < dimNum; ++j) {
            s *= shape[j];
        }
        stride[i] = shape[i] == 1 ? 0 : s;
    }
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape &selfShape = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &otherShape = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape &outShape = context->GetOutputShape(0)->GetOriginShape();

    uint32_t totalLength = static_cast<uint32_t>(outShape.GetShapeSize());
    uint32_t blockDim = std::min<uint32_t>(MAX_BLOCK_DIM, std::max<uint32_t>(1U, totalLength));

    int64_t outDims[MAX_DIM] = {1, 1, 1, 1};
    int64_t selfDims[MAX_DIM] = {1, 1, 1, 1};
    int64_t otherDims[MAX_DIM] = {1, 1, 1, 1};
    int64_t selfStrides[MAX_DIM] = {0, 0, 0, 0};
    int64_t otherStrides[MAX_DIM] = {0, 0, 0, 0};

    for (size_t i = 0; i < MAX_DIM; ++i) {
        outDims[i] = i < outShape.GetDimNum() ? outShape.GetDim(i) : 1;
    }
    FillShapeAndStride(selfShape, outShape, selfDims, selfStrides);
    FillShapeAndStride(otherShape, outShape, otherDims, otherStrides);

    Gcd123TilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.set_dimNum(static_cast<uint32_t>(outShape.GetDimNum()));
    tiling.set_outShape(outDims);
    tiling.set_selfShape(selfDims);
    tiling.set_otherShape(otherDims);
    tiling.set_selfStride(selfStrides);
    tiling.set_otherStride(otherStrides);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);

    size_t selfDim = selfShape->GetDimNum();
    size_t otherDim = otherShape->GetDimNum();
    size_t dimNum = std::max(selfDim, otherDim);
    if (dimNum > optiling::MAX_DIM) {
        return GRAPH_FAILED;
    }

    size_t selfPad = dimNum - selfDim;
    size_t otherPad = dimNum - otherDim;

    outShape->SetDimNum(dimNum);
    for (size_t i = 0; i < dimNum; ++i) {
        int64_t a = i < selfPad ? 1 : selfShape->GetDim(i - selfPad);
        int64_t b = i < otherPad ? 1 : otherShape->GetDim(i - otherPad);
        if (a != b && a != 1 && b != 1) {
            return GRAPH_FAILED;
        }
        outShape->SetDim(i, std::max(a, b));
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}

}  // namespace ge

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

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};

OP_ADD(Gcd123);

}  // namespace ops
