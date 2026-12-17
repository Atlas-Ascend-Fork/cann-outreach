/*!
 * \file less_equal_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LESS_EQUAL_TILING_DATA_H_
#define _LESS_EQUAL_TILING_DATA_H_

struct LessEqualTilingData {
    uint32_t totalLength = 0;  // 总元素数量（两个输入同 shape，取第 0 个输入计算）
    uint32_t tileNum = 1;      // 单核内分块数
};
#endif
