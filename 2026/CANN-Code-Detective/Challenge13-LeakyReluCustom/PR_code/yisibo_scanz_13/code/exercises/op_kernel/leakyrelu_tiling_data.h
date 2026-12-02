/*!
 * \file leakyrelu_tiling_data.h
 * \brief tiling data struct（紧凑 12B：减少 tiling 下发与解析开销）
 */

#ifndef _LEAKYRELU_TILING_DATA_H_
#define _LEAKYRELU_TILING_DATA_H_

#include <cstdint>

struct LeakyreluTilingData {
    uint32_t totalLength;    // 总元素数
    uint32_t tileNum;        // 每核切分块数（= ceil(blockFactor / TILE_TARGET)）
    float negativeSlope;     // 属性 α：负半轴斜率（Tiling 从算子属性读取下发）
};
#endif
