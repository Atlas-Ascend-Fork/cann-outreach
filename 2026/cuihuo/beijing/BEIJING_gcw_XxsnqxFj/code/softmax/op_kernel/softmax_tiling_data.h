/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 0;  // 保留字段
    int64_t ubFactor = 1;     // 单次 UB 处理的元素数（inner==1 时为行分块，否则为列块宽度）
    int64_t outer = 1;        // 归约轴前的元素数
    int64_t axis = 1;         // 归约轴长度
    int64_t inner = 1;        // 归约轴后的元素数
};
#endif
