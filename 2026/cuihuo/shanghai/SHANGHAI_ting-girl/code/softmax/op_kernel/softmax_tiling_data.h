/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量（连续路径为分块元素数，跨步路径为列数）
    int64_t inner = 1;        // softmax 轴长度 idx = (o*inner + t)*stride + s
    int64_t outer = 1;        // softmax 轴之前的元素个数
    int64_t stride = 1;       // softmax 轴之后的元素个数
    int64_t blockStart = 0;   // 本核处理的起始元素偏移
};
#endif