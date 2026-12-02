#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "register/tilingdata_base.h"

// atanh 算子的 TilingData 定义
// totalLength: 输入张量元素总数
// tileLength:  每次搬入/搬出 UB 的元素个数（8 的倍数）
BEGIN_TILING_DATA_DEF(AtanhTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Atanh, AtanhTilingData)

#endif // ATANH_TILING_H
