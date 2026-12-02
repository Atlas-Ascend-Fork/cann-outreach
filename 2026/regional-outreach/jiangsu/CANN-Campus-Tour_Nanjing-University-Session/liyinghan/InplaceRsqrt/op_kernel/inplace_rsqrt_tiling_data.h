/*!
 * \file inplace_rsqrt_tiling_data.h
 * \brief kernel 侧 TilingData（与 host 侧布局一致）
 */
#ifndef INPLACE_RSQRT_TILING_DATA_H
#define INPLACE_RSQRT_TILING_DATA_H

#include <cstdint>

struct InplaceRsqrtTilingData {
    int64_t totalNum = 0;     // 全局元素总数
    int64_t blockFactor = 0;  // 每个 AI Core 负责的元素数
    int64_t ubFactor = 0;     // 每核单次处理（UB 块）的元素数
};

#endif  // INPLACE_RSQRT_TILING_DATA_H
