/**
 * @file    add_custom.cpp
 * @brief   add_custom operator - Ascend C kernel implementation.
 *
 * Computes the element-wise addition z = x + y for two float16, 2-D
 * [N2, N1] tensors in ND format.
 *
 * The kernel reads the tiling parameters (totalSize / blockLen / blockCount)
 * produced on the host and processes the tensors block by block.
 */

#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

/**
 * @brief Element-wise addition kernel.
 *
 * @param[in]  queues     TQueues holding the auto copy-in (x, y) and
 *                        auto copy-out (z) buffers.
 * @param[in]  totalSize  Total number of elements in the tensors.
 * @param[in]  blockLen   Number of elements processed per block.
 * @param[in]  blockCount Number of blocks covering the whole tensor.
 */
template <typename T>
__aicore__ inline void AddCustomKernel(
    TQueues<T, T, T, QueueBase::DefaultCopyIn, QueueBase::DefaultCopyIn,
            QueueBase::DefaultCopyOut> &queues,
    const int64_t totalSize, const int64_t blockLen, const int64_t blockCount)
{
    for (int64_t i = 0; i < blockCount; ++i) {
        // The last block may hold fewer than blockLen elements.
        const int64_t curCount = (i == blockCount - 1)
            ? (totalSize - (blockCount - 1) * blockLen)
            : blockLen;
        // x and y have already been copied into queues.X[0] / queues.Y[0];
        // the result is written to queues.Z[0] and auto copied back to GM.
        Add(queues.Z[0], queues.X[0], queues.Y[0], curCount);
        queues.X = queues.X.Next();
        queues.Y = queues.Y.Next();
        queues.Z = queues.Z.Next();
    }
}

/**
 * @brief Operator kernel entry point.
 */
extern "C" __global__ void __add_custom__()
{
    // Read the tiling data computed on the host.
    AddCustomTiling tiling;
    AscendC::TilingData<AddCustomTiling> tilingData;
    tilingData.Init(tiling);
    const int64_t totalSize = tilingData.totalSize;
    const int64_t blockLen = tilingData.blockLen;
    const int64_t blockCount = tilingData.blockCount;

    // Build the TQueues: auto copy-in for x and y, auto copy-out for z.
    TQueues<float16, float16, float16, QueueBase::DefaultCopyIn,
            QueueBase::DefaultCopyIn, QueueBase::DefaultCopyOut> queues;
    queues.Init(blockCount, blockLen, blockCount, blockLen, blockCount, blockLen);

    AddCustomKernel<float16>(queues, totalSize, blockLen, blockCount);
}
