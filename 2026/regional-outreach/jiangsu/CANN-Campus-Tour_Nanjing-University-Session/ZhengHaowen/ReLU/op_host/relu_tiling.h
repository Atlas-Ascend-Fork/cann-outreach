#ifndef RELU_TILING_H
#define RELU_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 输入摊平后的总元素数（4D shape [N4,N3,N2,N1] 全部元素）
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);  // 每个流水分块（tile）的元素个数
END_TILING_DATA_DEF;

// 注册 tiling 数据到对应的算子
REGISTER_TILING_DATA_CLASS(Relu, TilingData)
}
#endif // RELU_TILING_H
