/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * atanh host-side tiling declarations.
 */
#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include <cstdint>

namespace ascendc {

/**
 * Tiling data shared between host and kernel.
 *
 * NOTE: field order and types must stay byte-identical to `TilingData` in
 * op_kernel/atanh_kernel.cpp, because the structure is serialized to GM and
 * parsed there.
 */
struct AtanhTilingData {
    uint32_t blockDim[4]; ///< Shape of the 4-D input [n4, n3, n2, n1]
    uint32_t calLength;   ///< Total number of elements to compute
    uint32_t blockSize;   ///< Number of elements processed per block
    uint32_t blockNum;    ///< Total number of blocks
};

/**
 * Host tiling entry for the atanh operator.
 *
 * Computes the tiling parameters (element count, block size, block count)
 * from the 4-D input shape. The CANN operator framework calls this routine
 * when scheduling the operator; the resulting `AtanhTilingData` is copied to
 * device memory and parsed by the kernel.
 *
 * @param[in]  inputShape shape of the input tensor, 4 elements [n4, n3, n2, n1]
 * @param[out] tilingData computed tiling data passed to the kernel
 */
void AtanhTiling(const uint32_t *inputShape, AtanhTilingData &tilingData);

} // namespace ascendc

#endif // ATANH_TILING_H
