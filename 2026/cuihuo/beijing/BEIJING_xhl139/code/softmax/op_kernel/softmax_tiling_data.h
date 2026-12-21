/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的 slice 数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量（即 softmax 轴长度）
    int64_t numSlices = 0;    // softmax slice 总数（outer * inner）
    int64_t axis = 0;         // softmax 轴长度
    int64_t inner = 1;        // softmax 轴右侧元素数量
};
#endif