#ifndef PHOTONGG_ADDCMUL_TILING_DATA_H
#define PHOTONGG_ADDCMUL_TILING_DATA_H
#include <cstdint>
struct AddcmulTilingData {
    uint32_t totalLength;
    uint32_t tileNum;
    float value;
};
#endif
