/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的任务数量（按行/按列块计）
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    int64_t outer = 0;        // 归一化轴之前的维度乘积
    int64_t axis = 0;         // 归一化轴长度
    int64_t inner = 0;        // 归一化轴之后的维度乘积
    int64_t colBlocks = 0;    // inner > 1 时列方向的分块数量
};
#endif
