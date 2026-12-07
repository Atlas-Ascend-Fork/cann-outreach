/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量

    // 多维 softmax 拆分信息：沿 dim 将输入视为 [outerSize, axisSize, innerSize]
    int64_t outerSize = 0;   // 轴外元素数量（dim 之前各维乘积）
    int64_t axisSize = 0;    // softmax 轴长度
    int64_t innerSize = 1;   // 轴内元素数量（dim 之后各维乘积）
    int64_t blockOuter = 0;  // 每个核处理的外层数量
    int64_t tileElems = 0;   // 行路径（innerSize<=1）单次搬入 UB 的元素数
    int64_t laneCap = 0;     // 通用路径单次处理的 inner 元素数
    int64_t chunkRows = 0;   // 通用路径单次处理的行数
};
#endif
