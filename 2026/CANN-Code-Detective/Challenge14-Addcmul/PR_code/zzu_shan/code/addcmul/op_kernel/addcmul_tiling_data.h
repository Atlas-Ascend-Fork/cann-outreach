/*!
 * \file addcmul_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ADDCMUL_TILING_DATA_H_
#define _ADDCMUL_TILING_DATA_H_

#include <cstdint>

#define ADDCMUL_DEFAULT_VALUE 1.0f
#define ADDCMUL_VALUE_TAG 0x4144434D564C5545ULL

struct AddcmulTilingData {
    int64_t totalNum = 0;                  // 总元素数量
    int64_t blockFactor = 1;               // 每核处理的元素数（32B 对齐）
    int64_t ubFactor = 0;                  // 单次 UB 循环元素数（32B 对齐）
    int64_t valueTag = 0;                  // 属性有效标记，见 ADDCMUL_VALUE_TAG
    float value = ADDCMUL_DEFAULT_VALUE;   // value 属性，随 tiling 下发 kernel
};
#endif