/*!
 * \file logaddexp_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LOGADDEXP_TILING_DATA_H_
#define _LOGADDEXP_TILING_DATA_H_

struct LogaddexpTilingData {
    int64_t totalNum = 0;     // 输入张量总元素个数
    int64_t blockFactor = 1;  // **单核处理最大元素数**：多核切分，每个AI Core分得多少个元素
    int64_t ubFactor = 0;     // **UB内单tile大小**：单核内部，UB一次能处理多少元素（受UB内存限制）
};
#endif