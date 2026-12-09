/*!
 * \file tanh_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _TANH_TILING_DATA_H_
#define _TANH_TILING_DATA_H_

#include <cstdint>

struct TanhTilingData {
    int64_t totalNum = 0;     // æ»åç´ æ°é
    int64_t blockFactor = 1;  // æ¯ä¸ªæ ¸å¤ççåç´ æ°é
    int64_t ubFactor = 0;     // æ¯æ¬¡ UB å¾ªç¯å¤ççåç´ æ°é
};
#endif
