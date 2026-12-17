/*!
 * \file addcmul_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ADDCMUL_TILING_DATA_H_
#define _ADDCMUL_TILING_DATA_H_

struct AddcmulTilingData {
    int64_t groupsPerCore = 0;
    int64_t extraCores = 0;
    int64_t granuleElems = 0;
    int64_t tileElems = 0;
    float value = 1.0f;
    uint32_t tailElems = 0;
};
#endif
