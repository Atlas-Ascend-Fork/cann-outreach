/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的行数（最后一维）或 lane 分组数（非最后一维）
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量（最后一维）或行数（非最后一维）
    int64_t outerSize = 1;    // dim 之前所有维度的乘积
    int64_t dimSize = 1;      // softmax 归约维度大小
    int64_t innerSize = 1;    // dim 之后所有维度的乘积
};
#endif
