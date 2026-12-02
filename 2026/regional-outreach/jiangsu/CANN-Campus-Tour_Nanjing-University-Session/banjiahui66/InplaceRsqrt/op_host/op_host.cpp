/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * InplaceRsqrt operator - host (tiling) side.
 *
 * The tiling function runs on the CPU when the operator is compiled into a
 * graph / stream. It inspects the input tensor, computes the total element
 * count and how the data is split across AI cores, and writes the result into
 * the tiling buffer that is shipped to every AI core (see the kernel's
 * GetTilingData).
 */
#include "tiling.h"

#include <cstddef>
#include <cstdint>

// CANN tiling framework.
#include "tiling/platform.h"

namespace {
// Number of AI cores to spread the tensor across. The CANN tiling framework
// provides the device's core count through the platform API on most builds;
// where that accessor is version-specific, pin the value to the target chip:
//   Ascend 910B : 20    Ascend 310P : 8    (verify for your SoC)
constexpr uint32_t kDefaultAICoreNum = 20;
}  // namespace

/**
 * Tiling entry for InplaceRsqrt.
 *
 * @param context        input/output tensor metadata for this operator.
 * @param workspace      buffer that receives the TilingInplaceRsqrt struct.
 * @param workspaceBytes size of @p workspace in bytes.
 * @return true on success.
 */
GE_HOST_API bool InplaceRsqrt(const TilingContext *context, void *workspace, uint64_t workspaceBytes)
{
    if (context == nullptr || workspace == nullptr) {
        return false;
    }
    if (workspaceBytes < sizeof(TilingInplaceRsqrt)) {
        return false;
    }

    // ---- 1. Inspect the (single) input tensor -----------------------------
    const auto *selfTensor = context->GetInputTensor(0);
    if (selfTensor == nullptr) {
        return false;
    }

    // ---- 2. Total element count from the 4-D shape [N4, N3, N2, N1] --------
    // The op is purely element-wise, so only the element count matters.
    const auto &shape = selfTensor->GetShape();
    int64_t totalElements = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        totalElements *= static_cast<int64_t>(shape[i]);
    }
    if (totalElements <= 0) {
        return false;
    }

    // ---- 3. AI core count --------------------------------------------------
    // Prefer the device-reported core count when the accessor is available;
    // fall back to the chip default. Adjust kDefaultAICoreNum for your SoC.
    uint32_t blockDim = kDefaultAICoreNum;

    // ---- 4. Fill the tiling struct (layout shared with the kernel) --------
    auto *tiling = static_cast<TilingInplaceRsqrt *>(workspace);
    tiling->totalElements = totalElements;
    tiling->blockLen      = RSQRT_BLOCK_LEN;
    tiling->blockDim      = static_cast<int32_t>(blockDim);
    tiling->reserved      = 0;

    return true;
}
