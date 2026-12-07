/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的任务数（inner==1 时为行数）
    int64_t ubFactor = 0;     // 末轴路径每次 UB 循环处理的元素数量
    int64_t rowNum = 0;       // 归一化行数（dim 之前所有维度的乘积）
    int64_t rowLen = 0;       // 归一化轴长度（dim 维大小）
    int64_t inner = 1;        // dim 之后所有维度的乘积
    int64_t innerBlock = 1;   // 非末轴路径每次处理的 inner 元素数量
    int64_t taskNum = 0;      // 非末轴路径总任务数（outer * innerBlocks）
};
#endif
