#ifndef RELU_TILING_H
#define RELU_TILING_H

#include "register/tiling.h"

BEGIN_TILING_DATA_DEF(ReluTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);   // 元素总数 N4*N3*N2*N1
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);    // 每个核每次循环处理的元素数(对齐前)
    TILING_DATA_FIELD_DEF(uint32_t, blockLength);   // 每个核处理的总长度(对齐后)
    TILING_DATA_FIELD_DEF(uint32_t, coreNum);       // 使用核数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Relu, ReluTilingData)

#endif // RELU_TILING_H
