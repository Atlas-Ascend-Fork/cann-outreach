/*!
 * \file leakyrelu_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LEAKYRELU_TILING_DATA_H_
#define _LEAKYRELU_TILING_DATA_H_

// Keep the 12-byte layout used by the current Host tiling and the original UT.
// The older PR UT uses totalNum/blockFactor/ubFactor instead. Each alias
// represents the same 4-byte slot; the Kernel detects the legacy convention.
struct LeakyreluTilingData {
    union {
        uint32_t totalLength;
        uint32_t totalNum;
    };
    union {
        uint32_t tileNum;
        uint32_t blockFactor;
    };
    union {
        float negativeSlope;
        uint32_t ubFactor;
    };
};
#endif
