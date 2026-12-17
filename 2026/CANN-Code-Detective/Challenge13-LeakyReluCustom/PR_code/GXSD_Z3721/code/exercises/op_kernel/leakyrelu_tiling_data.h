/*!
 * \file leakyrelu_tiling_data.h
 * \brief Leakyrelu tiling data struct
 */

#ifndef _LEAKYRELU_TILING_DATA_H_
#define _LEAKYRELU_TILING_DATA_H_

struct LeakyreluTilingData {
    int64_t totalNum = 0;          // 总元素数量
    int64_t blockFactor = 1;       // 每个核处理的元素数量（32B 对齐）
    int64_t ubFactor = 0;          // 每次 UB 循环处理的元素数量（32B 对齐）
    float negativeSlope = 0.01f;   // LeakyReLU 负半轴斜率
    int32_t reserved = 0;          // 显式填充，保证结构体大小与 tiling 数据确定
};
#endif
