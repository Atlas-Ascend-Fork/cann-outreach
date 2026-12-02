/*!
 * \file abs_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ABS_TILING_DATA_H_
#define _ABS_TILING_DATA_H_

#include <cstdint>

struct AbsTilingData {
    int64_t totalNum = 0;    // 输入张量总元素数
    int64_t blockFactor = 0; // 单个核负责的元素数
    int64_t ubFactor = 0;    // 核内单次搬入 UB 计算的元素数
};
#endif
