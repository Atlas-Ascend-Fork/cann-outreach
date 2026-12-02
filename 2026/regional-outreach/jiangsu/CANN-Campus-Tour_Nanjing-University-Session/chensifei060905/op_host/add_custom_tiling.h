#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
    // AddCustom 算子使用的 2 个 tiling 参数
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 总计算数据量（x 的总元素数，2D [N2,N1] 时为 N2*N1）
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);      // 每个 Core 上计算数据分块个数
END_TILING_DATA_DEF;

// 注册 tiling 数据到对应的算子
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
}

#endif  // ADD_CUSTOM_TILING_H
