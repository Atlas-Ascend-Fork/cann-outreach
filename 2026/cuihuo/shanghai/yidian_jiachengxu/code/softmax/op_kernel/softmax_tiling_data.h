/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t outer = 0;        // dim 之前各维度的乘积
    int64_t axisLen = 0;      // dim 维长度
    int64_t inner = 0;        // dim 之后各维度的乘积
    int64_t path = 0;         // 0: inner==1 沿最后一维(行内连续); 1: inner>1 跨步列切片
    int64_t tasksPerCore = 0; // 每个核处理的任务数(行数 或 (outer, innerTile) 任务对数)
    int64_t innerTile = 0;    // 跨步路径: inner 方向单次处理的元素数
    int64_t rowChunk = 0;     // 行路径: 单次处理的元素数(整行放不下 UB 时分趟)
};
#endif
