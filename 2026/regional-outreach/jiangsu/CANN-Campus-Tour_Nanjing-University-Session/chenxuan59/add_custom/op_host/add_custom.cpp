/**
 * @file add_custom.cpp
 * @brief Host-side definition and tiling implementation for add_custom.
 *
 * Operator : AddCustom
 * Formula  : z = x + y
 * Inputs   : x[N2, N1], y[N2, N1], both float16 / ND
 * Output   : z[N2, N1], float16 / ND
 *
 * The 2-D ND tensors are contiguous in memory, so the kernel flattens them to
 * totalLength = N2 * N1 elements and splits the work over the available AI
 * Vector cores.  No workspace is required.
 */

#include "add_custom_tiling.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {

// One 32-byte block contains 16 float16 values, which is also the alignment
// requirement of a normal DataCopy on the AI Core.
constexpr uint32_t kAlignElements = 16U;

// 4096 float16 values are 8 KiB.  With 3 queues x 2 buffers, the kernel uses
// 48 KiB of UB, which leaves enough space on 128 KiB UB products.
constexpr uint32_t kMaxTileLength = 4096U;

// Used only when the platform query does not provide a positive AIV count.
constexpr uint32_t kDefaultAivCoreNum = 8U;

inline uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

}  // namespace

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // Element-wise addition preserves the input shape exactly.
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(0) != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // ------------------------------------------------------------------
    // 1. Validate the operator specification:
    //    rank == 2, x.shape == y.shape, non-negative dims, float16.
    // ------------------------------------------------------------------
    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::StorageShape* yShape = context->GetInputShape(1);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& xOriginShape = xShape->GetOriginShape();
    const gert::Shape& yOriginShape = yShape->GetOriginShape();
    if (xOriginShape.GetDimNum() != 2U || yOriginShape.GetDimNum() != 2U) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0U; i < 2U; ++i) {
        const int64_t xDim = xOriginShape.GetDim(i);
        const int64_t yDim = yOriginShape.GetDim(i);
        if (xDim < 0 || yDim < 0 || xDim != yDim) {
            return ge::GRAPH_FAILED;
        }
    }

    const auto* xDesc = context->GetInputDesc(0);
    const auto* yDesc = context->GetInputDesc(1);
    if (xDesc == nullptr || yDesc == nullptr ||
        xDesc->GetDataType() != ge::DT_FLOAT16 ||
        yDesc->GetDataType() != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }

    const int64_t totalLength64 = xOriginShape.GetShapeSize();
    if (totalLength64 < 0) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t totalLength = static_cast<uint64_t>(totalLength64);
    // Leave room for the 32-byte alignment of blockLength so the uint32_t
    // tiling field cannot overflow for a tensor near the 4G-element limit.
    const uint64_t maxElementCount =
        static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) -
        static_cast<uint64_t>(kAlignElements);
    if (totalLength > maxElementCount) {
        return ge::GRAPH_FAILED;
    }

    // ------------------------------------------------------------------
    // 2. Query the AIV core count and choose an aligned, balanced split.
    // ------------------------------------------------------------------
    uint32_t coreNum = kDefaultAivCoreNum;
    if (context->GetPlatformInfo() != nullptr) {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        const uint32_t detectedCoreNum = platform.GetCoreNumAiv();
        if (detectedCoreNum > 0U) {
            coreNum = detectedCoreNum;
        }
    }

    uint32_t blockDim = 1U;
    uint64_t blockLength = 0U;
    if (totalLength > 0U) {
        // Never launch more cores than there are 32-byte blocks of work.
        const uint64_t usefulBlocks =
            (totalLength + kAlignElements - 1U) / kAlignElements;
        const uint32_t candidateBlocks = static_cast<uint32_t>(
            std::min<uint64_t>(static_cast<uint64_t>(coreNum), usefulBlocks));

        // Align every core's slice so its global-memory base address is
        // 32-byte aligned.  Pick the largest block count that still gives
        // every core some work (no empty tails).
        for (uint32_t blocks = candidateBlocks; blocks > 0U; --blocks) {
            const uint64_t elementsPerCore =
                (totalLength + blocks - 1U) / blocks;
            const uint64_t alignedBlockLength =
                AlignUp(elementsPerCore, kAlignElements);
            if (blocks == 1U ||
                static_cast<uint64_t>(blocks - 1U) * alignedBlockLength < totalLength) {
                blockDim = blocks;
                blockLength = alignedBlockLength;
                break;
            }
        }
    }

    uint32_t tileLength = kMaxTileLength;
    if (blockLength > 0U) {
        tileLength = static_cast<uint32_t>(
            std::min<uint64_t>(static_cast<uint64_t>(kMaxTileLength), blockLength));
    }

    // ------------------------------------------------------------------
    // 3. Persist tiling data and launch the kernel.
    // ------------------------------------------------------------------
    AddCustomTilingData tiling;
    tiling.set_totalLength(static_cast<uint32_t>(totalLength));
    tiling.set_blockLength(static_cast<uint32_t>(blockLength));
    tiling.set_tileLength(tileLength);

    context->SetBlockDim(blockDim);

    auto* rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (tiling.GetDataSize() > rawTilingData->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());

    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = 0U;

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore()
            .AddConfig("ascend910b")
            .AddConfig("ascend910_93")
            .AddConfig("ascend310b");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
