/**
 * Copyright (c) 2026.
 *
 * add_custom operator kernel (Ascend C).
 *
 * Function : element-wise addition   z = x + y
 * Inputs   : x, y  (2-D, [N2, N1])
 * Output   : z     (2-D, [N2, N1])
 * Dtype    : float16 (half precision)
 * Format   : ND (data-contiguous)
 *
 * The two inputs and the output are contiguous 2-D tensors, so the element-wise
 * add is treated as a 1-D stream of `totalElements = N2 * N1` values. The data is
 * split into `blockBytes`-sized blocks that flow through a double-buffered
 * pipeline: while block i is being computed and written back, block i+1 is being
 * DMA'd in. This overlaps the copy (vector/DT) engine with the cube/vector math.
 */

#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

namespace {

/**
 * Core element-wise add for a single AI core.
 *
 * @tparam T           element type (float16 => __half)
 * @param xGm          global-memory pointer to input x
 * @param yGm          global-memory pointer to input y
 * @param zGm          global-memory pointer to output z
 * @param totalBytes   total number of bytes to process (totalElements * sizeof(T))
 * @param blockBytes   bytes per block (a full block of x/y/z local memory)
 * @param pipeDim      number of local-memory buffers (>= 2 => double buffering)
 */
template <typename T>
__aicore__ inline void AddCustomImpl(const T *xGm, const T *yGm, T *zGm,
                                     const uint32_t totalBytes,
                                     const uint32_t blockBytes,
                                     const uint32_t pipeDim)
{
    // Number of elements in one full block
    const uint32_t blockElems = blockBytes / sizeof(T);

    // Local-memory (L1) buffers, pipeDim of each (double buffering)
    LocalTensor<T> localA[pipeDim];
    LocalTensor<T> localB[pipeDim];
    LocalTensor<T> localC[pipeDim];

    Pipe pipe;
    for (uint32_t i = 0; i < pipeDim; ++i) {
        pipe.InitBuffer(localA[i], blockBytes);
        pipe.InitBuffer(localB[i], blockBytes);
        pipe.InitBuffer(localC[i], blockBytes);
    }

    const uint32_t nBlocks = (totalBytes + blockBytes - 1) / blockBytes;

    // ---- Prefill: DMA the first block into slot 0 -------------------------
    const uint32_t preBytes = totalBytes < blockBytes ? totalBytes : blockBytes;
    DataCopy(localA[0], xGm, preBytes);
    DataCopy(localB[0], yGm, preBytes);

    // ---- Main loop: load block i+1, compute block i, write block i --------
    for (uint32_t i = 0; i < nBlocks; ++i) {
        const uint32_t curSlot  = i % pipeDim;
        const uint32_t nextSlot = (i + 1) % pipeDim;

        // 1) Prefetch the next block (runs on the DMA engine in parallel)
        if ((i + 1) < nBlocks) {
            const uint32_t nextOffset = (i + 1) * blockBytes;
            const uint32_t nextRemain = totalBytes - nextOffset;
            const uint32_t nextBytes  = nextRemain < blockBytes ? nextRemain : blockBytes;
            DataCopy(localA[nextSlot], xGm + nextOffset / sizeof(T), nextBytes);
            DataCopy(localB[nextSlot], yGm + nextOffset / sizeof(T), nextBytes);
        }

        // 2) Compute the current block: localC = localA + localB
        const uint32_t curOffset = i * blockBytes;
        const uint32_t curRemain = totalBytes - curOffset;
        const uint32_t curBytes  = curRemain < blockBytes ? curRemain : blockBytes;
        const uint32_t curElems  = curBytes / sizeof(T);
        Add(localC[curSlot], localA[curSlot], localB[curSlot], curElems);

        // 3) Write the current block back to global memory
        DataCopy(zGm + curOffset / sizeof(T), localC[curSlot], curBytes);
    }
}

}  // namespace

/**
 * Operator entry point. The framework passes the tiling data as the last
 * argument (a pointer to the host-side computed TilingAdd struct).
 *
 * @param x      global-memory address of input x
 * @param y      global-memory address of input y
 * @param z      global-memory address of output z
 * @param tiling global-memory address of the TilingAdd struct
 */
extern "C" __aicore__ void AddCustom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    TilingAdd tilingData = *reinterpret_cast<TilingAdd *>(tiling);

    if (tilingData.dtype == DataType::DT_FLOAT16) {
        AddCustomImpl<__half>(reinterpret_cast<const __half *>(x),
                              reinterpret_cast<const __half *>(y),
                              reinterpret_cast<__half *>(z),
                              tilingData.totalBytes,
                              tilingData.blockBytes,
                              tilingData.pipeDim);
    }
    // Only float16 is required for this operator; any other dtype is a no-op.
}
