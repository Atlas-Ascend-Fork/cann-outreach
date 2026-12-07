/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的归一化向量数量
    int64_t ubFactor = 0;     // 每次 UB 处理长度（等于 axisLen）
    int64_t axisLen = 0;      // softmax 轴长度
    int64_t innerDim = 0;     // 轴之后所有维度的乘积
    int64_t outerDim = 0;     // 轴之前所有维度的乘积
    int64_t vecNum = 0;       // 归一化向量数量 = outerDim * innerDim
    int64_t isBf16 = 0;       // 输入为 bfloat16 时置 1
};
#endif
