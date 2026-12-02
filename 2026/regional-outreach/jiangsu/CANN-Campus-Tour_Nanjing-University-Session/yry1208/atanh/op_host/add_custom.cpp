/**
 * @file add_custom.cpp
 * @brief Host implementation of add_custom: prototype, shape inference and tiling.
 *
 * Operator type : AddCustom
 * Kernel name   : add_custom
 * Formula       : z = x + y
 */

#include "add_custom_tiling.h"

#include "register/op_def_registry.h"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace optiling {
namespace {

constexpr uint64_t kUint32Max = std::numeric_limits<uint32_t>::max();

bool IsFloat16Tensor(const gert::TensorDesc *desc)
{
    return desc != nullptr && desc->GetDataType() == ge::DT_FLOAT16;
}

// This operator is defined for exactly two dimensions: [N2, N1].
bool HasValidTwoDimensionalShapes(const gert::StorageShape *xShape, const gert::StorageShape *yShape)
{
    if (xShape == nullptr || yShape == nullptr) {
        return false;
    }

    const gert::Shape &x = xShape->GetOriginShape();
    const gert::Shape &y = yShape->GetOriginShape();
    if (x.GetDimNum() != 2U || y.GetDimNum() != 2U) {
        return false;
    }

    for (size_t i = 0U; i < 2U; ++i) {
        // At tiling time every dimension must already be resolved. A negative
        // value would make the element count meaningless.
        if (x.GetDim(i) < 0 || y.GetDim(i) < 0 || x.GetDim(i) != y.GetDim(i)) {
            return false;
        }
    }
    return true;
}

uint32_t CalcBlockDim(uint64_t totalLength)
{
    uint64_t blocks = (totalLength + kMinElementsPerBlock - 1U) / kMinElementsPerBlock;
    if (blocks == 0U) {
        blocks = 1U; // zero-size tensor: one block returns immediately
    }
    if (blocks > kMaxBlockDim) {
        blocks = kMaxBlockDim;
    }
    return static_cast<uint32_t>(blocks);
}

uint32_t CalcTileLength(uint64_t totalLength, uint32_t blockDim)
{
    uint64_t perBlock = (totalLength + blockDim - 1U) / blockDim;
    uint64_t tileLength = perBlock < kDefaultTileLength ? perBlock : kDefaultTileLength;
    tileLength = ((tileLength + kAlignElements - 1U) / kAlignElements) * kAlignElements;
    if (tileLength == 0U) {
        tileLength = kAlignElements;
    }
    return static_cast<uint32_t>(tileLength);
}

} // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (!IsFloat16Tensor(context->GetInputDesc(0)) ||
        !IsFloat16Tensor(context->GetInputDesc(1)) ||
        !IsFloat16Tensor(context->GetOutputDesc(0))) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::StorageShape *yShape = context->GetInputShape(1);
    if (!HasValidTwoDimensionalShapes(xShape, yShape)) {
        return ge::GRAPH_FAILED;
    }

    const int64_t n2 = xShape->GetOriginShape().GetDim(0);
    const int64_t n1 = xShape->GetOriginShape().GetDim(1);
    if (static_cast<uint64_t>(n2) > kUint32Max || static_cast<uint64_t>(n1) > kUint32Max) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t totalLength64 = static_cast<uint64_t>(n2) * static_cast<uint64_t>(n1);
    if (totalLength64 > kUint32Max) {
        return ge::GRAPH_FAILED;
    }

    AddCustomTilingData *tilingData = context->GetTilingData<AddCustomTilingData>();
    if (tilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t totalLength = static_cast<uint32_t>(totalLength64);
    const uint32_t blockDim = CalcBlockDim(totalLength64);
    tilingData->totalLength = totalLength;
    tilingData->tileLength = CalcTileLength(totalLength64, blockDim);

    context->SetBlockDim(blockDim);

    // The kernel performs the whole computation on-chip and needs no workspace.
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = 0U;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (xShape->GetDimNum() != 2U || yShape->GetDimNum() != 2U) {
        return ge::GRAPH_FAILED;
    }

    for (size_t i = 0U; i < 2U; ++i) {
        const int64_t xDim = xShape->GetDim(i);
        const int64_t yDim = yShape->GetDim(i);
        // -1 is the framework marker for a dynamic dimension. Matching dynamic
        // dimensions are accepted; unequal dimensions are rejected.
        if (xDim < -1 || yDim < -1 || xDim != yDim) {
            return ge::GRAPH_FAILED;
        }
    }

    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 ||
        context->GetInputDataType(1) != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // AddConfig must contain the compute unit passed to the build. The
        // selected products all support DataCopyPad, which this kernel uses for
        // the final, possibly unaligned tile.
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b")
            .AddConfig("ascend910_93")
            .AddConfig("ascend310b");
    }
};
OP_ADD(AddCustom);
} // namespace ops
