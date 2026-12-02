#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "kernel_operator.h"

/**
 * Tiling 结构体：核侧通过 GET_TILING_DATA 读取，
 * 字段顺序与 host 侧 SetTilingData 中 Encode 的顺序保持一致
 */
struct AddCustomTilingData {
    uint32_t totalLength;  // 张量元素总数 N2 * N1
    uint32_t tileNum;      // 单核内切分的 tile 数
};

#endif  // ADD_CUSTOM_TILING_H
