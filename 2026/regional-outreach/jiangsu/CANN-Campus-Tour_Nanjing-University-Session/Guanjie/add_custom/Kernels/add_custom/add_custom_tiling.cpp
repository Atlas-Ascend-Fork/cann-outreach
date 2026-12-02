/**
 * Copyright (c) 2026.
 *
 * Host-side tiling for the add_custom operator.
 *
 * InitTiling runs on the host before launch. It reads the input tensor shape
 * (2-D: [N2, N1]) from the TilingBase, and fills the TilingAdd struct that the
 * kernel consumes:
 *   - totalBytes : N2 * N1 * sizeof(float16)
 *   - blockBytes : bytes of one block kept in L1 (bounded by local memory)
 *   - pipeDim    : number of L1 buffers (double buffering)
 *   - dtype      : element dtype (float16)
 */

#include "add_custom_tiling.h"

#include <cstdint>
#include <vector>

#include "tiling/platform.h"
#include "tiling/tiling_base.h"

namespace {

constexpr int32_t  MIN_CORE_NUM       = 1;
constexpr int32_t  MAX_CORE_NUM       = 20;

// One block of x/y/z in L1. 32 KB each * 3 tensors = 96 KB, well under the
// per-core L1 (192 KB on Ascend 310 / 910 series).
constexpr uint32_t DEFAULT_BLOCK_BYTES = 32768;

// Double buffering => 2 rotating buffers.
constexpr uint32_t DEFAULT_PIPE_DIM = 2;

}  // namespace

bool InitTiling(TilingAdd *tiling, const uint8_t *tilingParam)
{
    if (tiling == nullptr || tilingParam == nullptr) {
        return false;
    }

    const TilingBase *base = reinterpret_cast<const TilingBase *>(tilingParam);
    const TilingTensor input0 = base->GetInput(0);

    // Total elements = product of all shape dims. For 2-D [N2, N1] this is N2*N1.
    int64_t totalElements = 1;
    const std::vector<int64_t> &shape = input0.GetOriginShape();
    for (const int64_t dim : shape) {
        totalElements *= dim;
    }

    const int32_t dtype = static_cast<int32_t>(input0.GetDtype());

    // This operator is specified for float16 (2 bytes/element).
    const int32_t elemBytes = (dtype == DataType::DT_FLOAT16) ? 2 : 4;

    tiling->dtype      = dtype;
    tiling->totalBytes = static_cast<uint32_t>(totalElements) * static_cast<uint32_t>(elemBytes);

    // Pick a block size that fits the data and stays within L1.
    tiling->blockBytes = DEFAULT_BLOCK_BYTES;
    if (tiling->totalBytes < tiling->blockBytes) {
        tiling->blockBytes = tiling->totalBytes;
    }

    tiling->pipeDim = DEFAULT_PIPE_DIM;
    return true;
}
