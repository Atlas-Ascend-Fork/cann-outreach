#ifndef GCD123_TILING_H
#define GCD123_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    TILING_DATA_FIELD(uint32_t, totalNum, 0);      // broadcast 后输出元素总数
    TILING_DATA_FIELD(uint32_t, selfDimNum, 0);    // self 维度数（固定 4）
    TILING_DATA_FIELD(uint32_t, otherDimNum, 0);   // other 维度数（固定 4）
    TILING_DATA_FIELD(uint32_t, selfShape0, 0);
    TILING_DATA_FIELD(uint32_t, selfShape1, 0);
    TILING_DATA_FIELD(uint32_t, selfShape2, 0);
    TILING_DATA_FIELD(uint32_t, selfShape3, 0);
    TILING_DATA_FIELD(uint32_t, otherShape0, 0);
    TILING_DATA_FIELD(uint32_t, otherShape1, 0);
    TILING_DATA_FIELD(uint32_t, otherShape2, 0);
    TILING_DATA_FIELD(uint32_t, otherShape3, 0);
    TILING_DATA_FIELD(uint32_t, outShape0, 0);
    TILING_DATA_FIELD(uint32_t, outShape1, 0);
    TILING_DATA_FIELD(uint32_t, outShape2, 0);
    TILING_DATA_FIELD(uint32_t, outShape3, 0);
    TILING_DATA_FIELD(uint32_t, blockLength, 0);   // 每个核处理的元素数
    TILING_DATA_FIELD(uint32_t, tileLength, 0);    // 每次循环处理长度
    TILING_DATA_FIELD(uint32_t, blockNum, 0);      // 使用的核数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)
}
#endif // GCD123_TILING_H
