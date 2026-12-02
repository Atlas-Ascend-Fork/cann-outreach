/*
 * atanh_custom_tiling.h
 *
 * atanh 算子 TilingData 结构定义（host 侧与 kernel 侧共用）
 */

#ifndef ATANH_CUSTOM_TILING_H
#define ATANH_CUSTOM_TILING_H

#include <cstdint>

struct AtanhCustomTilingData {
    uint32_t totalLength;  // 元素总数（4维 shape [N4, N3, N2, N1] 的乘积）
    uint32_t tileNum;      // 每核切分的 tile 个数
};

#endif
