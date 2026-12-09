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
    float value = 1.0f;       // 属性 value 标量（y = input + value * x1 * x2）
    int32_t reserved = 0;     // 显式填充：保证结构体 32B、无未初始化 padding
};

static_assert(sizeof(AddcmulTilingData) == 32, "AddcmulTilingData must stay 32 bytes");
#endif
