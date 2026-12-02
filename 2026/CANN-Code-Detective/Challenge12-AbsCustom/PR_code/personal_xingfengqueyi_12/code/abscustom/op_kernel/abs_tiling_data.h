/*!
 * \file abs_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ABS_TILING_DATA_H_
#define _ABS_TILING_DATA_H_

#include <cstdint>

struct AbsTilingData {
    uint32_t totalLength; // 总元素数量
    uint32_t tileNum;     // 单核内分块数
};
#endif
