/*!
 * \file less_equal_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LESSEQUAL_TILING_DATA_H_
#define _LESSEQUAL_TILING_DATA_H_

struct LessEqualTilingData {
    int64_t totalNum = 0;     // total number of elements
    int64_t blockFactor = 1;  // number of elements handled by each block
    int64_t ubFactor = 0;     // number of elements handled by each UB loop
};
#endif
