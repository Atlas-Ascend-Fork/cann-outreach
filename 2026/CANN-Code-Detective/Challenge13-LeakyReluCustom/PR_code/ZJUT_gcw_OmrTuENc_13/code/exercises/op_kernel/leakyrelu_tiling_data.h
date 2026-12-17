/*!
 * \file leakyrelu_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LEAKYRELU_TILING_DATA_H_
#define _LEAKYRELU_TILING_DATA_H_

struct LeakyreluTilingData {
    int64_t totalNum = 0;         // 总元素数量
    int64_t blockFactor = 1;      // 每核处理元素数（32B 对齐）
    int64_t ubFactor = 0;         // 单次 UB 处理元素数（32B 对齐）
    int64_t lastBlockLength = 0;  // 最后一个核实际处理元素数（= totalNum - blockFactor*(coreNum-1)）
    float negativeSlope = 0.01f;  // 属性：负半轴斜率 α
};
#endif
