// ---------------------------------------------------------------------------
// atanh_tiling.h
//
// Tiling data shared between the CPU-side tiling function (atanh_tiling.cpp)
// and the AscendC kernel (atanh_ascendc.cpp) for the "atanh" operator.
//
// The CANN runtime serializes this struct (filled by the CPU-side tiling
// function) and hands each AICore a per-core copy, which the kernel reads
// back with GetTilingData(). The layout must therefore be byte-identical on
// both sides, and its total size must be a multiple of 8 bytes (CANN rule).
// ---------------------------------------------------------------------------
#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include <cstdint>

struct AtanhTilingData {
    uint32_t blockDim;      // number of float16 elements per DataCopy chunk
    uint32_t blockNum;      // full chunks assigned to this AICore
    uint32_t leftBlockLen;  // tail elements (< blockDim) assigned to this core
    uint32_t dataOffset;    // element offset of this core's slice in the tensor
    uint32_t coreNum;       // total number of AICores
    uint32_t reserve;       // padding -> struct size = 24 bytes (multiple of 8)
};

#endif  // ATANH_TILING_H
