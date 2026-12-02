// add_custom.cpp
// Ascend C kernel for the add_custom operator: z = x + y (element-wise).
// x / y / z are 2-D [N2, N1], float16, ND.
//
// Kernel entry `AddCustom` is the device-side implementation of op `add_custom`
// (the op build maps the op name to this entry).
//
// Tiling (row-parallel, defined in add_custom_tiling.h):
//   - The N2 axis is split into `totalBlockNum` blocks; each block owns
//     `blockDim[0]` full rows and the full row width (`blockDim[1]` == N1).
//   - A block copies its rows into UB in BUFFER_ELEMS-sized chunks, adds them
//     with the vector unit, and writes the result back to GM.
//   - The last block is clamped to the actual remaining rows via inputShape.

#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

extern "C" __aicore__ void AddCustom(__gm__ uint16_t *x, __gm__ uint16_t *y, __gm__ uint16_t *z,
                                     __gm__ AddCustomTiling *tiling)
{
    // Extra AI cores beyond the tiling have no work.
    const uint32_t blockIndex = GetBlockIdx();
    if (blockIndex >= tiling->totalBlockNum) {
        return;
    }

    const uint32_t n2 = tiling->inputShape[0];
    const uint32_t n1 = tiling->inputShape[1];
    const uint32_t rowsPerBlock = tiling->blockDim[0];

    // Rows owned by this block (last block may be a partial row range).
    const uint32_t rowStart = blockIndex * rowsPerBlock;
    uint32_t rowEnd = rowStart + rowsPerBlock;
    if (rowEnd > n2) {
        rowEnd = n2;
    }

    // UB buffers: fp16 elements (4096 * 2 B = 8 KB each).
    constexpr uint32_t BUFFER_ELEMS = 4096;
    __shared__ uint16_t xUb[BUFFER_ELEMS];
    __shared__ uint16_t yUb[BUFFER_ELEMS];
    __shared__ uint16_t zUb[BUFFER_ELEMS];

    for (uint32_t row = rowStart; row < rowEnd; ++row) {
        const uint32_t base = row * n1;
        for (uint32_t col = 0; col < n1; col += BUFFER_ELEMS) {
            const uint32_t count = (n1 - col < BUFFER_ELEMS) ? (n1 - col) : BUFFER_ELEMS;
            DataCopy(xUb, x + base + col, count);   // GM -> UB
            DataCopy(yUb, y + base + col, count);   // GM -> UB
            Add(zUb, xUb, yUb, count);              // vector add in UB
            DataCopy(z + base + col, zUb, count);   // UB -> GM
        }
    }
}
