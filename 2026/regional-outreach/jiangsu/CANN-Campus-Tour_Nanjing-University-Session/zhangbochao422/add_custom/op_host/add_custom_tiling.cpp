/**
 * @file    add_custom_tiling.cpp
 * @brief   add_custom operator - host-side tiling implementation.
 *
 * Computes the tiling parameters that the kernel uses to process the
 * tensors block by block.
 */

#include "add_custom_tiling.h"

#include <memory>

#include "register/tiling_base.h"
#include "register/op_def_registry.h"

namespace optiling {

// Number of elements processed per block. 256 float16 elements = 512 bytes,
// a comfortable size for the vector unit and the UB buffer.
constexpr int64_t kBlockLen = 256;

void AddCustomTilingFunc(aclnn::OpDesc *opDesc)
{
    auto tiling = std::make_shared<AddCustomTiling>();
    tiling->reserved = 0;

    // Both inputs share the same 2-D shape; read it from input[0] (x).
    const auto xDesc = opDesc->Input(0);
    const auto shape = xDesc.GetShape();
    const uint32_t dims = shape.GetDims();

    int64_t totalSize = 1;
    for (uint32_t i = 0; i < dims; ++i) {
        totalSize *= static_cast<int64_t>(shape.GetDim(i));
    }

    tiling->totalSize = totalSize;
    tiling->blockLen = kBlockLen;
    tiling->blockCount = (totalSize + kBlockLen - 1) / kBlockLen;

    opDesc->SetTilingData(tiling->GetTilingData());
}

}  // namespace optiling
