/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;   // 总元素数量
    int64_t outer = 1;      // softmax 轴之前的元素个数
    int64_t reduceLen = 1;  // softmax 轴长度
    int64_t inner = 1;      // softmax 轴之后的元素个数（softmax 轴为最后一维时为 1）
    int64_t tileLen = 0;    // inner 方向每个 tile 覆盖的元素数（inner==1 时无意义）
    int64_t numTiles = 0;   // inner 方向 tile 个数（inner==1 时为 0）
};
#endif
