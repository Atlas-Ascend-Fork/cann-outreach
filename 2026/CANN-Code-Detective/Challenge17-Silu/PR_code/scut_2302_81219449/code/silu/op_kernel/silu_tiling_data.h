#ifndef _SILU_TILING_DATA_H_
#define _SILU_TILING_DATA_H_

struct SiluTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
};

#endif