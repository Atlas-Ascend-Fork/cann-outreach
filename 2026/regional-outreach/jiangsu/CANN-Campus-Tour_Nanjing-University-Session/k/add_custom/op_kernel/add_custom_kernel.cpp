/**
 * @file add_custom_kernel.cpp
 * @brief Ascend C device-side kernel for add_custom operator
 *
 * z = x + y   (element-wise addition)
 *
 *   x : [N2, N1]  float16  ND
 *   y : [N2, N1]  float16  ND
 *   z : [N2, N1]  float16  ND
 *
 * ND layout: the last dim (N1) is contiguous, so the whole tensor is a
 * flat 1-D array of N2*N1 half-precision elements.  The kernel therefore
 * treats the data as a 1-D byte stream and processes it in fixed-size
 * blocks that fit in UB.
 */

#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

/**
 * @brief Ascend C kernel entry point
 *
 * @param x       GM address of input tensor  x
 * @param y       GM address of input tensor  y
 * @param z       GM address of output tensor z
 * @param tiling  GM address of AddTilingData
 */
extern "C" __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    const auto &tilingData = *reinterpret_cast<const AddTilingData *>(tiling);

    if (tilingData.totalBytes == 0) {
        return;
    }

    // Maximum number of half elements in one block
    const uint32_t maxBlockElems = tilingData.blockBytes / sizeof(half);

    // Allocate UB tensors (3 × 8 KB = 24 KB < 32 KB UB)
    LocalTensor<half> xUb = AllocTensor<half>(maxBlockElems);
    LocalTensor<half> yUb = AllocTensor<half>(maxBlockElems);
    LocalTensor<half> zUb = AllocTensor<half>(maxBlockElems);

    // ---- Full blocks ------------------------------------------------------
    for (uint32_t i = 0; i < tilingData.blockNum; ++i) {
        const uint32_t byteOffset = i * tilingData.blockBytes;
        const uint32_t elemCount  = tilingData.blockBytes / sizeof(half);

        // GM → UB : load x and y
        DataCopy(xUb, x + byteOffset, tilingData.blockBytes);
        DataCopy(yUb, y + byteOffset, tilingData.blockBytes);

        // UB : z = x + y  (element-wise)
        Add(zUb, xUb, yUb, elemCount);

        // UB → GM : store z
        DataCopy(z + byteOffset, zUb, tilingData.blockBytes);
    }

    // ---- Remainder (tail) -------------------------------------------------
    if (tilingData.remainBytes > 0) {
        const uint32_t byteOffset = tilingData.blockNum * tilingData.blockBytes;
        const uint32_t elemCount  = tilingData.remainBytes / sizeof(half);

        DataCopy(xUb, x + byteOffset, tilingData.remainBytes);
        DataCopy(yUb, y + byteOffset, tilingData.remainBytes);

        Add(zUb, xUb, yUb, elemCount);

        DataCopy(z + byteOffset, zUb, tilingData.remainBytes);
    }

    // Release UB tensors
    FreeTensor(xUb);
    FreeTensor(yUb);
    FreeTensor(zUb);
}
