#ifndef ADDCMUL_TILING_DATA_H
#define ADDCMUL_TILING_DATA_H
#include <cstdint>

struct AddcmulTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
    float value = 1.0f;
    uint32_t reserved = 0;
};
#endif
