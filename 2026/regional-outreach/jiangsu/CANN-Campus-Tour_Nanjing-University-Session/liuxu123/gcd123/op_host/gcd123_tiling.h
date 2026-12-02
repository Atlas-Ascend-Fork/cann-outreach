/**
 * @file gcd123_tiling.h
 *
 * Tiling data shared by the Host and Kernel sides of the gcd123 operator.
 * The Host side fills this struct in TilingFunc; the Kernel side reads it
 * back through GET_TILING_DATA / REGISTER_TILING_DEFAULT.
 *
 * All shapes are 4-D [N4, N3, N2, N1] in ND format.
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

struct Gcd123TilingData {
    uint64_t totalLength = 0;  // element count of the broadcast output

    uint32_t selfN4 = 0;
    uint32_t selfN3 = 0;
    uint32_t selfN2 = 0;
    uint32_t selfN1 = 0;

    uint32_t otherN4 = 0;
    uint32_t otherN3 = 0;
    uint32_t otherN2 = 0;
    uint32_t otherN1 = 0;

    uint32_t outN4 = 0;
    uint32_t outN3 = 0;
    uint32_t outN2 = 0;
    uint32_t outN1 = 0;
};

#endif  // GCD123_TILING_H
