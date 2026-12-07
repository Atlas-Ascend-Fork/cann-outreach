/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;    // 总元素数量
    int64_t blockFactor = 1; // 每个核处理的工作项数（innerSize==1 时为行数，否则为 tile 数）
    int64_t ubFactor = 1;    // innerSize>1 时一次 UB 循环处理的 axis 行数
    int64_t outerSize = 1;   // softmax 轴之前的元素数乘积
    int64_t axisSize = 1;    // softmax 轴长度
    int64_t innerSize = 1;   // softmax 轴之后的元素数乘积
    int64_t innerTile = 1;   // innerSize>1 时每个 tile 处理的 inner 列数
};
#endif
