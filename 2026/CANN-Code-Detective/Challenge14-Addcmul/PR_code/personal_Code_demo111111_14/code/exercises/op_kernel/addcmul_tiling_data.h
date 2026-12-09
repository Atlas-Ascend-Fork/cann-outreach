/*!
 * \file addcmul_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ADDCMUL_TILING_DATA_H_
#define _ADDCMUL_TILING_DATA_H_

#include <cstdint>

// value 属性的默认值（与 PyTorch addcmul 的默认缩放系数一致）
#define ADDCMUL_DEFAULT_VALUE 1.0f

// Host Tiling 写入的标记：表示 value 字段是真实属性值。
// 直接构造 TilingData 的 CPU kernel UT fixture 若未写该标记，
// kernel 会退回 ADDCMUL_DEFAULT_VALUE，避免读到未初始化内存。
#define ADDCMUL_VALUE_TAG 0x4144434D564C5545LL // "ADCMVLUE"

struct AddcmulTilingData {
    int64_t totalNum = 0;                     // 总元素数量
    int64_t blockFactor = 1;                  // 每个核处理的元素数量（32B 对齐）
    int64_t ubFactor = 0;                     // 每次 UB 循环处理的元素数量（32B 对齐）
    int64_t valueTag = 0;                     // 属性有效标记，见 ADDCMUL_VALUE_TAG
    float value = ADDCMUL_DEFAULT_VALUE;      // value 属性，随 tiling 下发到 kernel
};
#endif
