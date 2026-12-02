// add_custom_tiling.cpp
// Host-side tiling for the add_custom operator (z = x + y, 2-D float16 ND).
//
// This function is invoked by the graph engine when the operator is scheduled.
// It fills the AddCustomTiling struct that the kernel (op_kernel/add_custom.cpp)
// reads. The strategy is a row-parallel split over the N2 axis.

#include "add_custom_tiling.h"

#include <cstdint>

#include "tiling/base/tiling_api.h"
#include "tiling/common/tiling_data.h"
#include "tiling/platform/platform.h"

using namespace ge::tiling;
using namespace ge::graph;

namespace {
constexpr uint32_t kRank = 2;  // add_custom only supports 2-D tensors
}

// Host tiling entry. Signature fixed by the CANN tiling framework:
//   (const Context &context, TilingData *tilingData) -> Status
Status TilingAddCustom(const Context &context, TilingData *tilingData)
{
    // 1. Allocate the tiling buffer inside the framework's TilingData.
    AddCustomTiling *tiling = nullptr;
    const uint32_t tilingSize = sizeof(AddCustomTiling);
    TILING_API_CHK(SetTilingData(context, tilingData, &tiling, tilingSize));

    // 2. Read the input shape (x). y and z share the same shape.
    uint32_t dimCount = 0;
    int64_t shape[kRank] = {0, 0};
    TILING_API_CHK(GetInputShape(context, 0, &dimCount, shape));

    if (dimCount != kRank) {
        return FAILED;  // 2-D input is required
    }

    const uint32_t n2 = static_cast<uint32_t>(shape[0]);
    const uint32_t n1 = static_cast<uint32_t>(shape[1]);
    if (n1 == 0 || n2 == 0) {
        return FAILED;  // empty tensor is not supported
    }

    // 3. Row-parallel split: distribute the N2 rows over the available AI cores.
    const uint32_t coreCount = GetCoreCount(context);
    uint32_t rowsPerBlock = (n2 + coreCount - 1) / coreCount;
    if (rowsPerBlock == 0) {
        rowsPerBlock = 1;
    }
    const uint32_t numBlocks = (n2 + rowsPerBlock - 1) / rowsPerBlock;

    // 4. Fill the tiling consumed by the kernel.
    tiling->totalBlockNum = numBlocks;
    tiling->blockDim[0] = rowsPerBlock;
    tiling->blockDim[1] = n1;
    tiling->inputShape[0] = n2;
    tiling->inputShape[1] = n1;

    return SUCCESS;
}
