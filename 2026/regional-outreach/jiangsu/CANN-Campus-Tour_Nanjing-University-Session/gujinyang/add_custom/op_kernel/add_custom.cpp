/*!
 * \file add_custom.cpp
 * \brief Ascend C kernel for the add_custom operator.
 *
 * Function: element-wise addition z = x + y
 * Inputs:   x, y  - float16, 2-D [N2, N1], ND
 * Output:   z     - float16, 2-D [N2, N1], ND
 *
 * Tiling strategy: flatten to 1-D, process in blocks that fit in L1.
 */

#include "kernel_operator.h"
#include <cstdint>

#include "add_custom_tiling.h"

using namespace AscendC;

extern "C" __aicore__ inline void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    TPipe pipe;

    TQue<QuePosition::VECIN, 1> xBuf;
    TQue<QuePosition::VECIN, 1> yBuf;
    TQue<QuePosition::VECOUT, 1> zBuf;

    // Block size in elements (must match ADD_CUSTOM_BLOCK_SIZE in tiling).
    constexpr uint32_t BLOCK_SIZE = 32768;

    xBuf.InitBuffer(pipe, BLOCK_SIZE * sizeof(half));
    yBuf.InitBuffer(pipe, BLOCK_SIZE * sizeof(half));
    zBuf.InitBuffer(pipe, BLOCK_SIZE * sizeof(half));

    auto *tilingData = reinterpret_cast<optiling::AddCustomTilingData *>(tiling);
    const uint32_t totalBlockNum = tilingData->m_totalBlockNum;
    const uint32_t blockCount    = tilingData->m_blockCount;
    const uint32_t totalCount    = tilingData->m_totalCount;

    for (uint32_t blockIdx = 0; blockIdx < totalBlockNum; blockIdx++) {
        // Last block may hold fewer elements.
        uint32_t curCount =
            (blockIdx < totalBlockNum - 1u) ? blockCount
                                            : totalCount - (totalBlockNum - 1u) * blockCount;

        auto [xPipe, xAddr] = xBuf.Alloc<half>();
        auto [yPipe, yAddr] = yBuf.Alloc<half>();
        auto [zPipe, zAddr] = zBuf.Alloc<half>();

        // Copy x, y from GM (device HBM) to L1.
        CopyIn(x, xPipe, xAddr, curCount);
        CopyIn(y, yPipe, yAddr, curCount);

        // Element-wise addition on the vector unit: z = x + y
        Add(zPipe, zAddr, xPipe, xAddr, yPipe, yAddr, curCount);

        // Copy result z from L1 back to GM.
        CopyOut(z, zPipe, zAddr, curCount);

        // Release L1 buffers.
        zBuf.Free(zPipe);
        xBuf.Free(xPipe);
        yBuf.Free(yPipe);
    }
}
