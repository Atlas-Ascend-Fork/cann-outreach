/*!
 * \file less_equal_tiling_data.h
 * \brief LessEqual tiling data shared by op_host tiling and the kernel
 */

#ifndef _LESSEQUAL_TILING_DATA_H_
#define _LESSEQUAL_TILING_DATA_H_

// Alignment contract between host tiling and kernel:
//   ubFactor is a multiple of LESSEQUAL_TILE_ALIGN_ELEMENTS, so every UB
//   buffer (element buffers, the 1-bit compare mask, the byte-wide output and
//   the two half temporaries) occupies a whole number of 32B blocks. That is
//   required by InitBuffer and by the block-granular Compare/Select.
constexpr int64_t LESSEQUAL_TILE_ALIGN_ELEMENTS = 256;

struct LessEqualTilingData {
    int64_t totalNum = 0;     // element count of x1/x2/y
    int64_t blockFactor = 1;  // elements owned by one core (AIV)
    int64_t ubFactor = 0;     // elements processed per UB round on one core
};
#endif
