/**
 * @file add_custom_tiling.h
 * @brief Tiling data structure for add_custom operator
 *
 * Operator : add_custom
 * Function : z = x + y  (element-wise addition)
 *
 * x, y, z : 2-D tensor [N2, N1], float16, ND format
 *
 * ND means the last dim (N1) is contiguous in memory, so a 2-D tensor
 * is laid out as a flat 1-D array of N2*N1 elements.
 */
#pragma once

#include <cstdint>

/**
 * @brief Tiling data passed from host to device.
 *
 * All sizes are in **bytes**.
 */
typedef struct {
    uint32_t totalBytes;   ///< total bytes of the tensor  = N2 * N1 * sizeof(half)
    uint32_t blockBytes;   ///< bytes processed per iteration (<= UB budget per tensor)
    uint32_t blockNum;     ///< number of full blocks: totalBytes / blockBytes
    uint32_t remainBytes;  ///< leftover bytes:            totalBytes % blockBytes
} AddTilingData;

/**
 * @brief Compute tiling parameters (host side).
 *
 * @param[out] tiling      struct to fill
 * @param[in]  totalBytes  total bytes of the input/output tensor
 */
void AddCustomComputeTiling(AddTilingData *tiling, uint32_t totalBytes);
