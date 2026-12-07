/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的 softmax 向量（行）数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    int64_t outer = 0;        // 归一化轴之前所有维度的乘积
    int64_t axisLen = 0;      // 归一化轴长度
    int64_t inner = 0;        // 归一化轴之后所有维度的乘积
    int64_t isBf16 = 0;       // 输入是否为 bfloat16（schMode 0 内运行时区分）
};
#endif
