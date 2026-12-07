/*!
 * \file logaddexp_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LOGADDEXP_TILING_DATA_H_
#define _LOGADDEXP_TILING_DATA_H_

struct LogaddexpTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 0;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每个 UB tile 处理的元素数量
};
#endif