/**
 * Copyright (c) 2026. All rights reserved.
 *
 * @file atanh_tiling.h
 * @brief Tiling data definition for the atanh operator (shared by host and kernel).
 *
 * This struct defines the tiling parameters computed on the host (op_host) and
 * consumed by the AscendC kernel (op_kernel). For a unary element-wise operator
 * the kernel only needs the total element count, the block partitioning, and the
 * number of AI cores.
 */
#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include <cstdint>

namespace optiling {

/**
 * @brief atanh tiling data.
 *
 * The field layout must stay in sync between the host writer (InferTiling) and
 * the kernel reader (kernel entry point).
 */
struct AtanhTiling {
  uint32_t coreNum;   ///< Number of AI cores participating in the computation.
  uint32_t blockNum;  ///< Total number of data blocks (across all cores).
  uint32_t blockSize; ///< Number of float16 elements per block.
  uint64_t totalLen;  ///< Total number of elements in the input/output tensor.
};

/**
 * @brief Validate the inputs and fill the tiling data.
 * @param tiling   Output tiling data to be filled.
 * @param n4..n1   The 4-D input shape [N4, N3, N2, N1].
 * @param coreNum  Number of AI cores.
 * @return true on success, false otherwise.
 */
bool SetAtanhTiling(AtanhTiling *tiling, uint32_t n4, uint32_t n3, uint32_t n2, uint32_t n1,
                    uint32_t coreNum);

}  // namespace optiling

#endif  // ATANH_TILING_H
