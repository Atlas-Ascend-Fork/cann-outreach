#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include "register/tilingdata_base.h"

// gcd123 算子 TilingData 定义
// Shape 固定 4 维 [N4, N3, N2, N1]，数据类型 float16，数据格式 ND
BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    TILING_DATA_FIELD(uint32_t, totalLen);    // 输出元素总数（broadcast 后）
    TILING_DATA_FIELD(uint32_t, perCoreNum);  // 每个 AI Core 处理的元素数
    TILING_DATA_FIELD(uint32_t, selfNumel);   // 输入 self 元素总数
    TILING_DATA_FIELD(uint32_t, otherNumel);  // 输入 other 元素总数
    TILING_DATA_ARRAY(uint32_t, 4, dimSelf);  // self 各维大小
    TILING_DATA_ARRAY(uint32_t, 4, dimOther); // other 各维大小
    TILING_DATA_ARRAY(uint32_t, 4, dimOut);   // 输出各维大小（broadcast 后）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

#endif // GCD123_TILING_H
