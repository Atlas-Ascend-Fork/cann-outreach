/*!
 * \file less_equal_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LESS_EQUAL_TILING_DATA_H_
#define _LESS_EQUAL_TILING_DATA_H_

#include <cstdint>

#ifndef LESSEQUAL_MAX_BLOCKS
#define LESSEQUAL_MAX_BLOCKS 4
#endif
#ifndef LESSEQUAL_TILE_LENGTH
#define LESSEQUAL_TILE_LENGTH 4096
#endif
#ifndef LESSEQUAL_BUFFER_NUM
#define LESSEQUAL_BUFFER_NUM 1
#endif
#ifndef LESSEQUAL_SCALAR_SELECT
#define LESSEQUAL_SCALAR_SELECT 1
#endif

struct LessEqualTilingData {
    uint32_t totalLength;
    uint32_t tileNum; // Actual tiles per core, independent of queue depth.
};

namespace LessEqualPolicy {
constexpr uint32_t kTotalLength = 16384;
constexpr uint32_t kTileLength = LESSEQUAL_TILE_LENGTH;
constexpr uint32_t kBufferNum = LESSEQUAL_BUFFER_NUM;
constexpr uint32_t kMaxBlocks = LESSEQUAL_MAX_BLOCKS;
constexpr bool kScalarSelect = LESSEQUAL_SCALAR_SELECT != 0;
constexpr uint64_t kReservedUb = 8192;
constexpr uint64_t Align32(uint64_t value) { return (value + 31) / 32 * 32; }
constexpr uint64_t UserUb(uint32_t bytes, uint32_t tileLength = kTileLength,
                          uint32_t bufferNum = kBufferNum, bool scalarSelect = kScalarSelect) {
    // Input queues use the input dtype; Select temporaries use half for both supported dtypes.
    return 2 * bufferNum * Align32(tileLength * bytes) + bufferNum * Align32(tileLength) +
        (scalarSelect ? 1 : 3) * Align32(tileLength * (bytes == 4 ? 2 : bytes)) +
        Align32((tileLength + 7) / 8);
}
inline bool MakePlan(uint32_t availableAiv, uint64_t ubBytes, uint32_t elementBytes,
                     uint32_t& blocks, uint32_t& tiles) {
    if (availableAiv == 0 || (elementBytes != 2 && elementBytes != 4) ||
        kTileLength == 0 || (kTileLength % 128) != 0 || kBufferNum == 0 ||
        ubBytes < UserUb(elementBytes) + kReservedUb) return false;
    blocks = 1;
    while (blocks < kMaxBlocks && blocks * 2 <= availableAiv &&
           blocks * 2 <= kTotalLength / kTileLength &&
           kTotalLength % (blocks * 2 * kTileLength) == 0) blocks *= 2;
    const uint32_t blockLength = kTotalLength / blocks;
    tiles = blockLength / kTileLength;
    return tiles != 0 && kTotalLength % blocks == 0 &&
        blockLength % kTileLength == 0;
}
}

#endif
