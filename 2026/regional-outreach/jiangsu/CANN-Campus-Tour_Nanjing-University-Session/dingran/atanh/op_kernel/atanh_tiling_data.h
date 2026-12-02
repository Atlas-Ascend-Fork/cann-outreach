/*!
 * \file atanh_tiling_data.h
 * \brief atanh 算子 tiling 数据结构（host 侧填充，kernel 侧读取）
 */

#ifndef _ATANH_TILING_DATA_H_
#define _ATANH_TILING_DATA_H_

#include <cstdint>

struct AtanhTilingData {
    uint32_t totalLength;  // 总元素数（4 维 shape 各维相乘）
    uint32_t blockLength;  // 每核基准长度（16 元素倍数，half 下 32B 对齐）
    uint32_t tileLength;   // 核内单 tile 元素数（固定 1024）
};

#endif // _ATANH_TILING_DATA_H_
