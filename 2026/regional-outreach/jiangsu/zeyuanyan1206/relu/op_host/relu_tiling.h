#ifndef RELU_TILING_H
#define RELU_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(ReluTilingData)
    TILING_DATA_FIELD(uint32_t, totalLength); // 4 维 shape 的元素总数 N4*N3*N2*N1
    TILING_DATA_FIELD(uint32_t, tileNum);     // kernel 侧分片次数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Relu, ReluTilingData)
} // namespace optiling

#endif // RELU_TILING_H
