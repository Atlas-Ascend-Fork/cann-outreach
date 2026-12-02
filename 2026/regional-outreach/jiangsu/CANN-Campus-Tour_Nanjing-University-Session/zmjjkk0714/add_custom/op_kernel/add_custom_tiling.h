/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 TilingData 结构体定义（Host 侧与 Kernel 侧共享）
 *
 * totalLength : 输入张量的总元素个数（2 维 Shape [N2, N1] 时 totalLength = N2 * N1）
 * tileNum     : 每个核上数据分块的总数量
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数）
    uint32_t tileNum;      // 每个核上数据分块数量
};

#endif // ADD_CUSTOM_TILING_H
