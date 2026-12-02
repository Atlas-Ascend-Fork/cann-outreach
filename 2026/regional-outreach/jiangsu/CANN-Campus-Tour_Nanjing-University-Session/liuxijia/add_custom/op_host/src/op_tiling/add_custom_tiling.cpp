/**
 * @file add_custom_tiling.cpp
 * @brief Host-side tiling for the `add_custom` operator.
 *
 * Strategy: flatten the 2-D input [N2, N1] into a 1-D element sequence and
 * split the total element count across the available AI cores. Every core is
 * given a contiguous element range; the per-core count is rounded DOWN to a
 * multiple of VECTOR_SIZE (16 half) so the kernel's vector loop stays aligned,
 * and the last core receives the remainder (which may include a partial
 * trailing vector that the kernel handles explicitly).
 */
#include "add_custom_tiling.h"

#include "tiling/tiling_base.h"
#include "tiling/tiling_data.h"

namespace ge {

namespace {
// Must match the kernel's VECTOR_SIZE (16 half == one 32-byte vector block).
constexpr uint32_t VECTOR_SIZE = 16;
} // namespace

TilingData *AddCustomTiling(ge::TilingContext *context)
{
    auto *tilingData = context->AllocTensorSize<TilingData>();

    // ---- input shape (2-D: [N2, N1]) -> total element count ----
    const ge::Tensor *x = context->GetInputTensor(0);
    const auto &dims = x->GetShape().GetShapeDim();
    int64_t totalSize = 1;
    for (const auto &dim : dims) {
        totalSize *= dim;
    }
    tilingData->totalSize = static_cast<uint32_t>(totalSize);

    // ---- number of participating AI cores ----
    const auto *aicore = context->GetCurAICoreNum();
    uint32_t coreNum = static_cast<uint32_t>(aicore->GetAICoreNum());
    if (coreNum == 0) {
        coreNum = 1;
    }
    tilingData->blockNum = coreNum;

    // ---- split totalSize across cores ----
    const uint32_t total = static_cast<uint32_t>(totalSize);
    // per-core count, a multiple of VECTOR_SIZE (at least one vector)
    uint32_t perCore = (total / coreNum / VECTOR_SIZE) * VECTOR_SIZE;
    if (perCore == 0) {
        perCore = VECTOR_SIZE;
    }
    tilingData->perCoreCount = perCore;
    // the last core takes everything left over (may be a partial vector)
    tilingData->lastCoreCount = total - static_cast<uint32_t>(coreNum - 1) * perCore;

    return tilingData;
}

} // namespace ge
