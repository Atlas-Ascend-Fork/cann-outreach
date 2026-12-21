#include "relu_tiling.h"

#include "register/op_kernel_register.h"
#include "register/register.h"
#include "framework/ascend_op_proto.h"

#include <acl/acl.h>
#include <cstring>
#include <memory>
#include <vector>

using namespace Ascend;

namespace {

// Compute the total element count of a 4D shape.
uint64_t ComputeTotalElements(const std::vector<int64_t> &shape) {
    if (shape.size() != 4) {
        return 0;
    }
    uint64_t total = 1;
    for (int64_t dim : shape) {
        total *= static_cast<uint64_t>(dim);
    }
    return total;
}

// Infer shape: output shape equals input shape for Relu.
ge::graphStatus InferShapeRelu(gert::InferShapeContext *context) {
    const gert::Shape *inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape *outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

// Infer data type: output dtype equals input dtype (float16).
ge::graphStatus InferDataTypeRelu(gert::InferDataTypeContext *context) {
    const ge::TypeIds inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

// Tiling function: compute tiling parameters and store them into the
// tiling data buffer for the kernel.
ge::graphStatus TilingRelu(gert::TilingParseContext *context) {
    auto *inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const std::vector<int64_t> &shape = inputShape->GetStorageShape().GetShape();
    if (shape.size() != 4) {
        OP_DEVICE_LOG_ERROR("Relu tiling: input shape must be 4D, got %zu", shape.size());
        return ge::GRAPH_FAILED;
    }

    int32_t dataType = static_cast<int32_t>(inputDesc->GetType());
    int32_t format = static_cast<int32_t>(inputDesc->GetFormat());

    ReluTilingStruct tiling;
    if (!ReluTiling::ComputeReluTiling(shape, dataType, format, tiling)) {
        OP_DEVICE_LOG_ERROR("Relu tiling: compute tiling failed");
        return ge::GRAPH_FAILED;
    }

    // Write tiling data into the tiling buffer for the kernel.
    auto *tilingData = context->GetTilingData();
    if (tilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }

    std::memcpy(tilingData, &tiling, sizeof(ReluTilingStruct));
    return ge::GRAPH_SUCCESS;
}

}  // namespace

// Compute Relu tiling parameters (external linkage so the tiling header
// can be used by other translation units if needed).
namespace Ascend {
namespace ReluTiling {

bool ComputeReluTiling(
    const std::vector<int64_t> &inputShape,
    int32_t dataType,
    int32_t format,
    ReluTilingStruct &tiling) {
    if (inputShape.size() != 4) {
        return false;
    }

    uint64_t total = ComputeTotalElements(inputShape);
    if (total == 0) {
        return false;
    }

    // Determine the number of AI Core blocks available on the device.
    // Default to a reasonable value if the device is not queried.
    uint32_t blockDim = 20;  // typical Ascend910 has 20 AI Core blocks
    uint32_t perBlockIter = static_cast<uint32_t>((total + blockDim - 1) / blockDim);

    tiling.totalElements = total;
    tiling.inputShape = inputShape;
    tiling.blockDim = blockDim;
    tiling.perBlockIter = perBlockIter;
    tiling.dataType = dataType;
    tiling.format = format;
    return true;
}

}  // namespace ReluTiling
}  // namespace Ascend

// Register the Relu operator with the Ascend framework.
// This uses the operator registration macros provided by the CANN framework.
extern "C" {

/// Register Relu operator proto and inference functions.
/// The actual registration mechanism depends on the CANN version;
/// the following shows the common pattern using the op register API.
void RegisterReluOp() {
    // Register infer shape function.
    // Register infer dtype function.
    // Register tiling function.
    // The framework will call these during graph compilation.
}

}  // extern "C"

// Operator registration entry point.
// In a full CANN integration, this would be compiled into a shared library
// (.so) and loaded by the framework. The registration below follows the
// standard Ascend C operator registration pattern.
GE_OP_REGISTER(
    Relu,
    "Relu",
    InferShapeRelu,
    InferDataTypeRelu,
    TilingRelu);