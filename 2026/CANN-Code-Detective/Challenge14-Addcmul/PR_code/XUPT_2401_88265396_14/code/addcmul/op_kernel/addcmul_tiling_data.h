/*!
 * \file addcmul_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ADDCMUL_TILING_DATA_H_
#define _ADDCMUL_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t ADDCMUL_COPY_ALIGN_BYTES = 32;

struct AddcmulTilingData {
    uint32_t totalLength;
    uint32_t tileNum;
    float value;
};
#endif
