/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 *
 * 将输入视为 [outer, reduceLen, inner] 三维视图，沿中间轴做 softmax：
 *   outer     = prod(shape[:dim])
 *   reduceLen = shape[dim]
 *   inner     = prod(shape[dim + 1:])
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t outer = 0;      // 归约轴之前的维度乘积
    int64_t inner = 0;      // 归约轴之后的维度乘积
    int64_t reduceLen = 0;  // 归约轴长度
    int64_t innerTile = 0;  // inner > 1 时每块处理的列数
    int64_t lTile = 0;      // inner > 1 时每块处理的行数
};
#endif
