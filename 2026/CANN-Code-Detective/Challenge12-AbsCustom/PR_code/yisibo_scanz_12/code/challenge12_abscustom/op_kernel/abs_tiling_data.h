/*!
 * \file abs_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ABS_TILING_DATA_H_
#define _ABS_TILING_DATA_H_

#include <cstdint>

struct AbsTilingData {
    int64_t totalNum;    // 输入张量总元素数
    int64_t blockFactor; // 单核处理元素数（按 DataCopy 32B 对齐）
    int64_t ubFactor;    // 核内单次循环处理元素数
};
#endif
