/*!
 * \file tanh_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _TANH_TILING_DATA_H_
#define _TANH_TILING_DATA_H_

#include <cstdint>

// AscendC::Tanh 高阶 API 使用 float 作为中间精度：
// float 输入需要 1 份 float 临时空间，half 输入需要 2 份 float 临时空间。
constexpr int64_t TANH_TMP_BYTES_FP32 = 4;
constexpr int64_t TANH_TMP_BYTES_FP16 = 8;

struct TanhTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
