/**
 * @file gcd123.cpp
 *
 * Host-side implementation of the gcd123 operator:
 *   - operator prototype registration (OpDef)
 *   - 4-D ND broadcast shape inference
 *   - output data-type inference
 *   - tiling data generation
 *
 * Semantics:
 *   out[i] = gcd(round(|self[i]|), round(|other[i]|))
 * where self and other are broadcast element-wise along [N4, N3, N2, N1].
 */
#include <cstdint>

#include "register/op_def_registry.h"

#include "gcd123_tiling.h"

namespace {

constexpr int32_t GCD123_DIM_NUM = 4;

// Number of AI cores used by the kernel. Adjust to the target platform if
// a different degree of parallelism is desired.
constexpr uint32_t GCD123_NUM_BLOCKS = 8;

// right-aligned 4-D broadcast: every dimension pair must be equal or one
// of them must be 1. Returns false for any incompatible shape.
bool Broadcast4D(const gert::Shape &selfShape, const gert::Shape &otherShape,
                 gert::Shape &outShape)
{
    if (selfShape.GetDimNum() != GCD123_DIM_NUM ||
        otherShape.GetDimNum() != GCD123_DIM_NUM) {
        return false;
    }

    for (int32_t d = 0; d < GCD123_DIM_NUM; ++d) {
        const int64_t s = selfShape.GetDim(d);
        const int64_t o = otherShape.GetDim(d);
        if (s < 0 || o < 0) {
            return false;  // dynamic dimensions are not supported
        }
        if (s == o) {
            outShape.SetDim(d, s);
        } else if (s == 1) {
            outShape.SetDim(d, o);
        } else if (o == 1) {
            outShape.SetDim(d, s);
        } else {
            return false;
        }
    }
    return true;
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    const gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // Re-check the broadcast relation here as well: some call paths invoke
    // tiling without going through InferShape.
    gert::Shape expected(GCD123_DIM_NUM);
    if (!Broadcast4D(*selfShape, *otherShape, expected)) {
        return ge::GRAPH_FAILED;
    }
    for (int32_t d = 0; d < GCD123_DIM_NUM; ++d) {
        if (expected.GetDim(d) != outShape->GetDim(d)) {
            return ge::GRAPH_FAILED;
        }
    }

    Gcd123TilingData *tiling = context->GetTilingData<Gcd123TilingData>();
    tiling->totalLength = static_cast<uint64_t>(outShape->GetShapeSize());

    tiling->selfN4 = static_cast<uint32_t>(selfShape->GetDim(0));
    tiling->selfN3 = static_cast<uint32_t>(selfShape->GetDim(1));
    tiling->selfN2 = static_cast<uint32_t>(selfShape->GetDim(2));
    tiling->selfN1 = static_cast<uint32_t>(selfShape->GetDim(3));

    tiling->otherN4 = static_cast<uint32_t>(otherShape->GetDim(0));
    tiling->otherN3 = static_cast<uint32_t>(otherShape->GetDim(1));
    tiling->otherN2 = static_cast<uint32_t>(otherShape->GetDim(2));
    tiling->otherN1 = static_cast<uint32_t>(otherShape->GetDim(3));

    tiling->outN4 = static_cast<uint32_t>(outShape->GetDim(0));
    tiling->outN3 = static_cast<uint32_t>(outShape->GetDim(1));
    tiling->outN2 = static_cast<uint32_t>(outShape->GetDim(2));
    tiling->outN1 = static_cast<uint32_t>(outShape->GetDim(3));

    context->SetSimdNumBlocks(GCD123_NUM_BLOCKS);

    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;  // no workspace is required
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape inferred(GCD123_DIM_NUM);
    if (!Broadcast4D(*selfShape, *otherShape, inferred)) {
        return ge::GRAPH_FAILED;
    }
    *outShape = inferred;
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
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

        // Keep AddConfig consistent with ASCEND_SOC_SERIES in CMakeLists.txt.
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(Gcd123);

}  // namespace ops
