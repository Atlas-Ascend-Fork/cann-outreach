/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 独立归约切片数
    int64_t blockFactor = 1;  // 每个核处理的切片数
    int64_t axisSize = 1;
    int64_t innerSize = 1;  // 归约轴之后各维的元素数     // 归约轴长度
};
#endif
