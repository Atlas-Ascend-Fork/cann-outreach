#ifndef RELU_TILING_H
#define RELU_TILING_H

#include "register/op_kernel_register.h"
#include "register/register.h"

#include <vector>

namespace Ascend {
namespace ReluTiling {

// Relu operator tiling parameters.
// Shape is 4D ND: [N4, N3, N2, N1].
// Data type: float16.
struct ReluTilingStruct {
    // Total number of elements in the input tensor.
    uint64_t totalElements;

    // Input/output tensor shape (4D, ND format).
    std::vector<int64_t> inputShape;

    // Number of AI Core blocks used for tiling.
    uint32_t blockDim;

    // Number of elements processed per block iteration.
    uint32_t perBlockIter;

    // Input/output data type id (float16).
    int32_t dataType;

    // Input/output format id (ND).
    int32_t format;

    ReluTilingStruct()
        : totalElements(0),
          inputShape(),
          blockDim(1),
          perBlockIter(0),
          dataType(0),
          format(0) {}
};

// Compute Relu tiling parameters.
// Returns true on success.
bool ComputeReluTiling(
    const std::vector<int64_t> &inputShape,
    int32_t dataType,
    int32_t format,
    ReluTilingStruct &tiling);

}  // namespace ReluTiling
}  // namespace Ascend

#endif  // RELU_TILING_H