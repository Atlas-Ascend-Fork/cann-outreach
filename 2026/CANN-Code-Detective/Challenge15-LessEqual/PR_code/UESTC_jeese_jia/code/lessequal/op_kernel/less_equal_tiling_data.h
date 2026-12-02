/*!
 * \file less_equal_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LESS_EQUAL_TILING_DATA_H_
#define _LESS_EQUAL_TILING_DATA_H_

#include <cstdint>

struct LessEqualTilingData {
    uint32_t totalLength; // 总元素数量
    uint32_t tileNum;     // 单核内分块数
};
#endif
