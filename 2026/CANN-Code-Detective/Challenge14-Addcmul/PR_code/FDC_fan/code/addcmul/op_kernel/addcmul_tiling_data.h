/*!
 * \file addcmul_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ADDCMUL_TILING_DATA_H_
#define _ADDCMUL_TILING_DATA_H_

struct AddcmulTilingData {
    int64_t totalNum = 0;     // total number of elements
    int64_t blockFactor = 1;  // number of elements handled by each block
    int64_t ubFactor = 0;     // number of elements handled by each UB loop
    float value = 1.0f;       // multiplier scalar from the "value" attribute
};
#endif