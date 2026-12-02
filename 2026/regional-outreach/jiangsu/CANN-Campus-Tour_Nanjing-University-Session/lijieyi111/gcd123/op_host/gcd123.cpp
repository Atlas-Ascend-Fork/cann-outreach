/**
 * Gcd123 host implementation: shape inference, dtype inference, tiling and
 * operator prototype registration.
 *
 * The operator is intentionally restricted to the contract of this project:
 * two float16 ND inputs of rank 4 with broadcast-compatible shapes, and one
 * float16 ND output of rank 4.
 */

#include <cstdio>
#include <limits>

#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

#include "../op_kernel/gcd123_tiling.h"

namespace {

constexpr size_t kInputSelf = 0U;
constexpr size_t kInputOther = 1U;
constexpr size_t kOutputOut = 0U;
constexpr int64_t kMinElementsPerCore = 256;

ge::graphStatus Fail(const char* message)
{
    std::fprintf(stderr, "[Gcd123][ERROR] %s\n", message);
    return ge::GRAPH_FAILED;
}

bool BroadcastDim(int64_t lhs, int64_t rhs, int64_t& result)
{
    if (lhs <= 0 || rhs <= 0) {
        return false;
    }
    if (lhs == rhs) {
        result = lhs;
        return true;
    }
    if (lhs == 1) {
        result = rhs;
        return true;
    }
    if (rhs == 1) {
        result = lhs;
        return true;
    }
    return false;
}

bool ReadRank4Shape(const gert::Shape& shape, int64_t (&dims)[GCD123_RANK])
{
    if (shape.GetDimNum() != static_cast<size_t>(GCD123_RANK)) {
        return false;
    }
    for (int32_t i = 0; i < GCD123_RANK; ++i) {
        dims[i] = shape.GetDim(static_cast<size_t>(i));
        if (dims[i] <= 0) {
            return false;
        }
    }
    return true;
}

bool FillInputStrides(const int64_t (&inputDims)[GCD123_RANK], const int64_t (&outputDims)[GCD123_RANK],
                      int64_t (&strides)[GCD123_RANK])
{
    int64_t contiguous[GCD123_RANK] = {0, 0, 0, 1};
    for (int32_t i = static_cast<int32_t>(GCD123_RANK) - 2; i >= 0; --i) {
        if (contiguous[i + 1] > std::numeric_limits<int64_t>::max() / inputDims[i + 1]) {
            return false;
        }
        contiguous[i] = contiguous[i + 1] * inputDims[i + 1];
    }

    for (int32_t i = 0; i < GCD123_RANK; ++i) {
        if (inputDims[i] == outputDims[i]) {
            strides[i] = contiguous[i];
        } else if (inputDims[i] == 1) {
            strides[i] = 0;
        } else {
            return false;
        }
    }
    return true;
}

bool GetBlockDim(gert::TilingContext* context, int64_t totalNum, int64_t& blockDim)
{
    int64_t coreNum = 1;
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        platform_ascendc::PlatformAscendC platform(platformInfo);
        int64_t aivCoreNum = static_cast<int64_t>(platform.GetCoreNumAiv());
        if (aivCoreNum > 0) {
            coreNum = aivCoreNum;
        }
    }

    blockDim = totalNum / kMinElementsPerCore;
    if (totalNum % kMinElementsPerCore != 0) {
        ++blockDim;
    }
    if (blockDim > coreNum) {
        blockDim = coreNum;
    }
    if (blockDim > totalNum) {
        blockDim = totalNum;
    }
    if (blockDim < 1) {
        blockDim = 1;
    }
    return true;
}

} // namespace

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return Fail("InferShape context is null");
    }

    const gert::Shape* selfShape = context->GetInputShape(kInputSelf);
    const gert::Shape* otherShape = context->GetInputShape(kInputOther);
    gert::Shape* outputShape = context->GetOutputShape(kOutputOut);
    if (selfShape == nullptr || otherShape == nullptr || outputShape == nullptr) {
        return Fail("InferShape received a null shape");
    }

    int64_t selfDims[GCD123_RANK] = {0, 0, 0, 0};
    int64_t otherDims[GCD123_RANK] = {0, 0, 0, 0};
    int64_t outputDims[GCD123_RANK] = {0, 0, 0, 0};
    if (!ReadRank4Shape(*selfShape, selfDims) || !ReadRank4Shape(*otherShape, otherDims)) {
        return Fail("self and other must both be static rank-4 tensors with positive dimensions");
    }
    for (int32_t i = 0; i < GCD123_RANK; ++i) {
        if (!BroadcastDim(selfDims[i], otherDims[i], outputDims[i])) {
            return Fail("self and other are not broadcast-compatible");
        }
    }

    outputShape->SetDimNum(static_cast<size_t>(GCD123_RANK));
    for (int32_t i = 0; i < GCD123_RANK; ++i) {
        outputShape->SetDim(static_cast<size_t>(i), outputDims[i]);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return Fail("InferDataType context is null");
    }
    if (context->GetInputDataType(kInputSelf) != ge::DT_FLOAT16 ||
        context->GetInputDataType(kInputOther) != ge::DT_FLOAT16) {
        return Fail("self and other must both be float16");
    }
    context->SetOutputDataType(kOutputOut, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return Fail("Tiling context is null");
    }

    auto selfDesc = context->GetInputDesc(kInputSelf);
    auto otherDesc = context->GetInputDesc(kInputOther);
    auto outputDesc = context->GetOutputDesc(kOutputOut);
    if (selfDesc == nullptr || otherDesc == nullptr || outputDesc == nullptr) {
        return Fail("tiling could not obtain all tensor descriptors");
    }
    if (selfDesc->GetDataType() != ge::DT_FLOAT16 || otherDesc->GetDataType() != ge::DT_FLOAT16 ||
        outputDesc->GetDataType() != ge::DT_FLOAT16) {
        return Fail("only float16 tensors are supported");
    }

    auto selfShapeInfo = context->GetInputShape(kInputSelf);
    auto otherShapeInfo = context->GetInputShape(kInputOther);
    auto outputShapeInfo = context->GetOutputShape(kOutputOut);
    if (selfShapeInfo == nullptr || otherShapeInfo == nullptr || outputShapeInfo == nullptr) {
        return Fail("tiling could not obtain all tensor shapes");
    }

    const gert::Shape selfShape = selfShapeInfo->GetStorageShape();
    const gert::Shape otherShape = otherShapeInfo->GetStorageShape();
    const gert::Shape outputShape = outputShapeInfo->GetStorageShape();

    int64_t selfDims[GCD123_RANK] = {0, 0, 0, 0};
    int64_t otherDims[GCD123_RANK] = {0, 0, 0, 0};
    int64_t outputDims[GCD123_RANK] = {0, 0, 0, 0};
    if (!ReadRank4Shape(selfShape, selfDims) || !ReadRank4Shape(otherShape, otherDims) ||
        !ReadRank4Shape(outputShape, outputDims)) {
        return Fail("all tensors must be static rank-4 tensors with positive dimensions");
    }

    int64_t inferredDims[GCD123_RANK] = {0, 0, 0, 0};
    for (int32_t i = 0; i < GCD123_RANK; ++i) {
        if (!BroadcastDim(selfDims[i], otherDims[i], inferredDims[i])) {
            return Fail("self and other are not broadcast-compatible");
        }
        if (inferredDims[i] != outputDims[i]) {
            return Fail("out shape is not the broadcast shape of self and other");
        }
    }

    int64_t totalNum = 1;
    for (int32_t i = 0; i < GCD123_RANK; ++i) {
        if (totalNum > std::numeric_limits<int64_t>::max() / outputDims[i]) {
            return Fail("the output tensor is too large");
        }
        totalNum *= outputDims[i];
    }

    Gcd123TilingData* tiling = context->GetTilingData<Gcd123TilingData>();
    if (tiling == nullptr) {
        return Fail("tiling buffer is null");
    }
    *tiling = Gcd123TilingData{};
    tiling->totalNum = totalNum;
    for (int32_t i = 0; i < GCD123_RANK; ++i) {
        tiling->outputDims[i] = outputDims[i];
    }
    if (!FillInputStrides(selfDims, outputDims, tiling->selfStrides) ||
        !FillInputStrides(otherDims, outputDims, tiling->otherStrides)) {
        return Fail("failed to derive broadcast strides");
    }

    int64_t blockDim = 1;
    if (!GetBlockDim(context, totalNum, blockDim)) {
        return Fail("failed to determine the AI vector core count");
    }
    tiling->blockDim = static_cast<uint32_t>(blockDim);
    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return Fail("failed to obtain the workspace size buffer");
    }
    workspaceSizes[0] = 0U;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char* name) : OpDef(name)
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

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b")
            .AddConfig("ascend910_93");
    }
};

OP_ADD(Gcd123);

} // namespace ops
