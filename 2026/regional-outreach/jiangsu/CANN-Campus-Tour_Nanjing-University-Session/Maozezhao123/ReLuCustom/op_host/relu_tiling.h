#ifndef RELU_TILING_H
#define RELU_TILING_H
#include "kernel_tiling/kernel_tiling.h"

BEGIN_TILING_DATA_DEF(ReLUTiling)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);
    TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(ReLuCustom, ReLUTiling)

#endif // RELU_TILING_H
