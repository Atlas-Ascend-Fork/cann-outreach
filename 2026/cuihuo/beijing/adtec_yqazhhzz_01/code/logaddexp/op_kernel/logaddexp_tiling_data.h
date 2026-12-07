/*!
 * \file logaddexp_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LOGADDEXP_TILING_DATA_H_
#define _LOGADDEXP_TILING_DATA_H_

struct LogaddexpTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    int64_t fullRounds = 0;   // 每轮覆盖所有向量核，所有块均为完整块
    int64_t tailElements = 0; // 最后一轮剩余的元素数量
};
#endif
