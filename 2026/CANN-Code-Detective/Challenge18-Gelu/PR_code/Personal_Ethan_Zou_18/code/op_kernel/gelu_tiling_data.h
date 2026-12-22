#ifndef _GELU_TILING_DATA_H_
#define _GELU_TILING_DATA_H_
#include <cstdint>
struct GeluTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 512;
    int64_t ubFactor = 0;
};
#endif
