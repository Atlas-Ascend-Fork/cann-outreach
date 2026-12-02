/*!
 * \file addcmul_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ADDCMUL_TILING_DATA_H_
#define _ADDCMUL_TILING_DATA_H_

struct AddcmulTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    float value = 1.0f;       // 属性：乘积缩放系数 value
    float reserved0 = 0.0f;
    float reserved1 = 0.0f;
};
#endif
