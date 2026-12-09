/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    // 逻辑视图: x 视为 [outer, reduce, inner], 沿 reduce 轴做 softmax
    int64_t outer = 0;
    int64_t reduce = 0;
    int64_t inner = 0;
    int64_t mode = 0;   // 0: inner == 1 (末轴归约, 行连续); 1: inner > 1 (跨步归约)
    int64_t coreNum = 1;
    // mode 0
    int64_t rowsPerCore = 0;
    int64_t rowsPerTile = 0;
    // mode 1
    int64_t totalTasks = 0;
    int64_t tasksPerCore = 0;
    int64_t innerBlock = 0;
    int64_t reduceChunk = 0;
};

#endif
