#ifndef _CLIP_BY_VALUE_TILING_DATA_H_
#define _CLIP_BY_VALUE_TILING_DATA_H_
#include <cstdint>
struct ClipByValueTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 512;
    int64_t ubFactor = 0;
};
#endif
