/*!
 * \file less_equal_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LESS_EQUAL_TILING_DATA_H_
#define _LESS_EQUAL_TILING_DATA_H_

struct LessEqualTilingData {
    int64_t totalNum = 0;     // 输入总元素数
    int64_t blockFactor = 1;  // 单个核负责的元素数
    int64_t ubFactor = 0;     // 单次 UB 循环处理的元素数
};
#endif
