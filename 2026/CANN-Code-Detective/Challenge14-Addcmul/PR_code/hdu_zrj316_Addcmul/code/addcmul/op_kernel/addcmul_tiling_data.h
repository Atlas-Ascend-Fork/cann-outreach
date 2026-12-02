/*!
 * \file addcmul_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ADDCMUL_TILING_DATA_H_
#define _ADDCMUL_TILING_DATA_H_

struct AddcmulTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量（已按 32 元素对齐，保证各核 GM 起址 32B 对齐）
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    float value = 1.0f;       // 乘积缩放系数，y = input + value * x1 * x2
    int32_t reserved = 0;     // 保留字段，使结构体按 8 字节对齐
};
#endif
