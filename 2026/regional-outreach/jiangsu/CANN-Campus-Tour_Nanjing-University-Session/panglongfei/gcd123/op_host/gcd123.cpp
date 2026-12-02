/**
 * @file gcd123.cpp
 *
 * Host-side implementation of the Gcd123 custom operator (AscendC framework,
 * CANN "register" / opbuild flow). This file provides:
 *
 *   1. Operator prototype registration (OpDef "gcd123"):
 *        inputs : self  (REQUIRED, float16, ND, 4D)
 *                 other (REQUIRED, float16, ND, 4D)
 *        output : out   (REQUIRED, float16, ND, 4D)
 *   2. Output shape inference: NumPy-style 4D broadcast of self and other.
 *   3. Output data-type inference: identical to the input data type.
 *   4. Tiling: serializes self/other/out shapes and element counts into
 *      Gcd123TilingData for the kernel, and selects the AI-core block count.
 *
 * Semantics (applied element-wise over the broadcast shape):
 *   out[i] = gcd(round(|self[i]|), round(|other[i]|))
 *
 * GCD is an integer operation, so each float16 value is rounded to the
 * nearest integer (ties away from zero) after taking the absolute value, and
 * the Euclidean algorithm is applied. Zeros are handled naturally:
 *   gcd(0, a) == gcd(a, 0) == |a| ,  gcd(0, 0) == 0 .
 */
#include <cstdint>
#include <cstddef>

#include "register/op_def_registry.h"

#include "gcd123_tiling.h"

namespace optiling {

// Default logical number of AI cores the flattened output is split across.
// The kernel derives its own index range from (GetBlockNum, GetBlockIdx), so
// any value in [1, 65535] is valid; for best utilization set it to the
// physical AI-core count of the target platform (AscendC::GetCoreNumAiv).
constexpr uint32_t GCD123_BLOCK_DIM = 20;

// Load a gert::Shape into a fixed GCD123_NDIM element buffer, left-padding
// with 1 for tensors with fewer dimensions (broadcast-compatible padding).
static bool LoadDims(const gert::Shape &shape, int64_t *dims)
{
    const int64_t dimNum = shape.GetDimNum();
    if (dimNum <= 0 || dimNum > static_cast<int64_t>(GCD123_NDIM)) {
        return false;
    }
    for (uint32_t i = 0; i < GCD123_NDIM; ++i) {
        dims[i] = 1;
    }
    const int64_t offset = static_cast<int64_t>(GCD123_NDIM) - dimNum;
    for (int64_t i = 0; i < dimNum; ++i) {
        dims[offset + i] = shape.GetDim(i);
    }
    return true;
}

// NumPy-style broadcast of two 4D dimension vectors. Returns false when the
// shapes are not mutually broadcastable (per-dim sizes differ and neither
// is 1).
static bool BroadcastDims(const int64_t *selfDims, const int64_t *otherDims, int64_t *outDims)
{
    for (uint32_t i = 0; i < GCD123_NDIM; ++i) {
        const int64_t sd = selfDims[i];
        const int64_t od = otherDims[i];
        if (sd == od || sd == 1 || od == 1) {
            outDims[i] = (sd > od) ? sd : od;
        } else {
            return false;
        }
    }
    return true;
}

static int64_t Product(const int64_t *dims)
{
    int64_t length = 1;
    for (uint32_t i = 0; i < GCD123_NDIM; ++i) {
        length *= dims[i];
    }
    return length;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    Gcd123TilingData tiling;
    int64_t selfShape[GCD123_NDIM] = {1, 1, 1, 1};
    int64_t otherShape[GCD123_NDIM] = {1, 1, 1, 1};
    int64_t outShape[GCD123_NDIM] = {1, 1, 1, 1};

    if (!LoadDims(*context->GetInputShape(0), selfShape) ||
        !LoadDims(*context->GetInputShape(1), otherShape) ||
        !BroadcastDims(selfShape, otherShape, outShape)) {
        return ge::GRAPH_FAILED;
    }

    const int64_t selfLength = Product(selfShape);
    const int64_t otherLength = Product(otherShape);
    const int64_t totalLength = Product(outShape);
    if (selfLength <= 0 || otherLength <= 0 || totalLength <= 0) {
        return ge::GRAPH_FAILED;
    }

    // Never ask for more blocks than there are elements.
    uint32_t blockDim = GCD123_BLOCK_DIM;
    if (totalLength < static_cast<int64_t>(blockDim)) {
        blockDim = static_cast<uint32_t>(totalLength);
    }
    if (blockDim == 0) {
        blockDim = 1;
    }
    context->SetBlockDim(blockDim);

    tiling.set_selfLength(selfLength);
    tiling.set_otherLength(otherLength);
    tiling.set_totalLength(totalLength);
    tiling.set_selfShape(selfShape);
    tiling.set_otherShape(otherShape);
    tiling.set_outShape(outShape);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // This operator requires no workspace.
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

// Output shape = NumPy-style broadcast of the two 4D input shapes.
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    int64_t selfDims[optiling::GCD123_NDIM] = {1, 1, 1, 1};
    int64_t otherDims[optiling::GCD123_NDIM] = {1, 1, 1, 1};
    int64_t outDims[optiling::GCD123_NDIM] = {1, 1, 1, 1};

    if (!optiling::LoadDims(*context->GetInputShape(0), selfDims) ||
        !optiling::LoadDims(*context->GetInputShape(1), otherDims) ||
        !optiling::BroadcastDims(selfDims, otherDims, outDims)) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape *outShape = context->GetOutputShape(0);
    outShape->SetDimNum(optiling::GCD123_NDIM);
    for (uint32_t i = 0; i < optiling::GCD123_NDIM; ++i) {
        outShape->SetDim(i, outDims[i]);
    }
    return ge::GRAPH_SUCCESS;
}

// GCD is a pure element-wise op: the output data type equals the input type
// (float16 in this operator).
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

// Operator prototype. The registered operator name is "gcd123".
class gcd123 : public OpDef {
public:
    explicit gcd123(const char *name) : OpDef(name)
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

        // Supported Ascend SoC configurations.
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910")
            .AddConfig("ascend910b")
            .AddConfig("ascend310p")
            .AddConfig("ascend310b");
    }
};

OP_ADD(gcd123);

} // namespace ops
