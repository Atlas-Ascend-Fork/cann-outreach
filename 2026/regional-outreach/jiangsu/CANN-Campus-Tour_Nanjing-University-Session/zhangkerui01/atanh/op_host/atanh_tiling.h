/*
 * atanh 算子 Tiling 结构定义（Host / Kernel 共用）
 *
 * atanh(x) = 0.5 * ln((1 + x) / (1 - x))
 * 输入：一个 4 维 ND float16 张量 x，形状 [N4, N3, N2, N1]
 * 输出：一个 4 维 ND float16 张量 y，形状与输入相同
 */
#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AtanhTilingData)
    TILING_DATA_FIELD(uint32_t, totalLength);    // 全部核需要处理的元素总数
    TILING_DATA_FIELD(uint32_t, blockLength);    // 单核需要处理的元素个数（向上取整均分）
    TILING_DATA_FIELD(uint32_t, tileNum);        // 单核循环搬运/计算的次数
    TILING_DATA_FIELD(uint32_t, tileLength);     // 单次循环处理的元素个数（按 16 对齐）
    TILING_DATA_FIELD(uint32_t, lastTileLength); // 末次循环处理的元素个数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AtanhTilingData, AtanhTilingData)

} // namespace optiling

#endif // ATANH_TILING_H
