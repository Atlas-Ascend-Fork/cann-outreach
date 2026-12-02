/*!
 * \file clip_by_value_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CLIP_BY_VALUE_TILING_DATA_H_
#define _CLIP_BY_VALUE_TILING_DATA_H_

struct ClipByValueTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    int64_t minIsScalar = 0;  // clip_value_min 是否为标量（1=标量广播语义）
    int64_t maxIsScalar = 0;  // clip_value_max 是否为标量（1=标量广播语义）
};
#endif
