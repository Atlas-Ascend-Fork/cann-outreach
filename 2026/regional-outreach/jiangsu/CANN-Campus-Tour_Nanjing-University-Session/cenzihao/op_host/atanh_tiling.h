#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include <cstdint>

struct AtanhTilingData {
    uint64_t totalLength;
    uint32_t tileLength;
    uint32_t tmpBufferBytes;
};

#endif  // ATANH_TILING_H
