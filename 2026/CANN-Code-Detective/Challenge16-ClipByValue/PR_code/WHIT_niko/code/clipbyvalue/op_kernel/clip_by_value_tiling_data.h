/*!
 * \file clip_by_value_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CLIP_BY_VALUE_TILING_DATA_H_
#define _CLIP_BY_VALUE_TILING_DATA_H_

#include <cstdint>

struct ClipByValueTilingData {
    uint32_t totalLength = 0;  // 总元素数量（三个输入同形状，取 x 的形状逐维相乘）
    uint32_t tileNum = 0;      // 每个核内的 tile 个数，tileLength = blockLength / tileNum
};
#endif