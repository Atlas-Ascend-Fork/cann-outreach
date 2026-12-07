/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

#include <cstdint>

namespace NsSoftmax {
constexpr int64_t kRowTile = 8192;
constexpr int64_t kColumnTile = 256;
constexpr int32_t kUbBlockBytes = 32;
}

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每核处理的行数或列块数
    int64_t ubFactor = 0;     // 每次搬入 UB 的最大元素数
    int64_t axisLength = 1;   // Softmax 归约轴长度
    int64_t innerSize = 1;    // 归约轴之后的维度乘积
};
#endif
