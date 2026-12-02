#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

constexpr int32_t GCD123_RANK = 4;

/**
 * Host -> kernel tiling data for the broadcast Gcd operator.
 *
 * The output tensor is treated as a contiguous rank-4 tensor.  For each
 * input, a stride of 0 means that the corresponding output dimension is
 * broadcast.  All offsets are element offsets (not byte offsets).
 */
struct Gcd123TilingData {
    int64_t totalNum;
    int64_t outputDims[GCD123_RANK];
    int64_t selfStrides[GCD123_RANK];
    int64_t otherStrides[GCD123_RANK];
    uint32_t blockDim;
    uint32_t reserved;
};

#endif // GCD123_TILING_H
