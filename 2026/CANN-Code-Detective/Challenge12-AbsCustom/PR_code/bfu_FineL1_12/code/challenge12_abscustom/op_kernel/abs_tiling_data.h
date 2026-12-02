/*!
 * \file abs_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ABS_TILING_DATA_H_
#define _ABS_TILING_DATA_H_

struct AbsTilingData {
    int64_t totalNum = 0;     // 输入 Tensor 的总元素数量
    int64_t blockFactor = 1;  // 每个 Block 负责的最大元素数量（按 32B 对齐）
    int64_t ubFactor = 0;     // 每次搬入 UB 的元素数量
};
#endif
