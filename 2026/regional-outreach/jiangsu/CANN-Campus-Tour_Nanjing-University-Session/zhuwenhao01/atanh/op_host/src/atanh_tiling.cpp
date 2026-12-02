/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * atanh host-side tiling implementation.
 *
 * The 4-D ND float16 tensor is flattened into a 1-D element stream and split
 * into fixed-size blocks. Each block is a multiple of 16 float16 elements
 * (i.e. a 32-byte boundary) so that `DataCopy` alignment requirements are met
 * at every block start. Blocks are distributed round-robin across AICores by
 * the kernel via GetCoreId() / GetBlockNum(), so the host only has to decide
 * the block granularity.
 */
#include "atanh_tiling.h"

namespace ascendc {

/// Number of elements per block: 8192 float16 = 16KB per buffer.
/// The kernel keeps 6 such buffers, 96KB in total, safely below the 256KB
/// unified buffer.
static constexpr uint32_t kDefaultBlockSize = 8192;

/// Number of input/output dimensions (4-D ND).
static constexpr uint32_t kRank = 4;

void AtanhTiling(const uint32_t *inputShape, AtanhTilingData &tilingData)
{
    // 1. Record the 4-D shape and compute the total element count.
    uint64_t calLength = 1;
    for (uint32_t i = 0; i < kRank; ++i) {
        tilingData.blockDim[i] = inputShape[i];
        calLength *= inputShape[i];
    }
    tilingData.calLength = static_cast<uint32_t>(calLength);

    // 2. Fix the per-block element count (multiple of 16 for alignment).
    tilingData.blockSize = kDefaultBlockSize;

    // 3. Total number of blocks; the last block may hold fewer elements,
    //    which the kernel handles via its `curLen` clamp.
    tilingData.blockNum =
        (tilingData.calLength + tilingData.blockSize - 1) / tilingData.blockSize;
}

} // namespace ascendc
