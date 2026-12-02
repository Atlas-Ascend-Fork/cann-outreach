// add_custom_tiling.h
// Shared tiling definition for the add_custom operator (z = x + y).
//
// This header is included by BOTH the host side
//   (op_host/src/add_custom_tiling.cpp, op_host/src/register_op_def.cc)
// and the kernel side
//   (op_kernel/add_custom.cpp).
// The field layout below therefore MUST stay identical on host and kernel.

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// add_custom : z = x + y  (element-wise)
//   x / y / z : 2-D tensor, shape [N2, N1], float16, ND
//
// Tiling strategy (row-parallel over the N2 axis):
//   - The N2 (row) axis is split into `totalBlockNum` blocks (one per AI core).
//   - Each block owns `blockDim[0]` full rows and the full row width
//     (`blockDim[1]` == N1).
//   - `inputShape` holds [N2, N1] so the kernel can clamp the last partial
//     block (fewer than `blockDim[0]` rows).
//
// The struct is allocated in GM by the host tiling and read directly by the
// kernel (it is small, POD, 16-byte aligned).
struct __attribute__((aligned(16))) AddCustomTiling {
    uint32_t totalBlockNum;   // number of AI cores (blocks) launched
    uint32_t blockDim[2];     // [rows per block, cols per block]
    uint32_t inputShape[2];   // [N2, N1]
};

#endif  // ADD_CUSTOM_TILING_H
