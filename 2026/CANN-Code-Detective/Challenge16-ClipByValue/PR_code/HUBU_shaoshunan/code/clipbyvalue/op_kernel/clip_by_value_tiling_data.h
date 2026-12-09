/*!
 * \file clip_by_value_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CLIPBYVALUE_TILING_DATA_H_
#define _CLIPBYVALUE_TILING_DATA_H_

struct ClipByValueTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    // 每次 UB 循环处理的元素数量（32B 对齐，低 2 位保留）：
    //   bit0: clip_value_min 为标量(元素数为1)，按标量广播处理
    //   bit1: clip_value_max 为标量(元素数为1)，按标量广播处理
    int64_t ubFactor = 0;
};
#endif