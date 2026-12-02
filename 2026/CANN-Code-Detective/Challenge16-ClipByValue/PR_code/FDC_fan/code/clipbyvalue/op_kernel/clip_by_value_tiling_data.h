/*!
 * \file clip_by_value_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CLIPBYVALUE_TILING_DATA_H_
#define _CLIPBYVALUE_TILING_DATA_H_

struct ClipByValueTilingData {
    int64_t totalNum = 0;     // total number of elements
    int64_t blockFactor = 1;  // number of elements handled by each block
    int64_t ubFactor = 0;     // number of elements handled by each UB loop
};
#endif