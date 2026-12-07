/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的行数
    int64_t ubFactor = 0;     // 单次 UB 处理的最大元素数（inner==1 按 softmax 轴切分，否则按列方向切分）
    int64_t rowNum = 0;       // 归约行数（outer * inner）
    int64_t axisLen = 0;      // softmax 轴长度
    int64_t inner = 1;        // softmax 轴之后的连续元素数
};
#endif
