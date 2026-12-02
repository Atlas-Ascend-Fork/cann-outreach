/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 TilingData 结构定义（Host 侧与 Kernel 侧共享）。
 *
 * TilingData 承载 Host 侧 Tiling 计算后、传递给 Kernel 侧指导并行切分的参数：
 *   - totalLength：输入张量的总元素个数（2D [N2, N1] 即 N2 * N1）
 *   - tileNum    ：每个核上总计算数据分块个数
 *
 * 该文件放在 op_kernel 目录，Kernel 侧直接 #include，Host 侧通过相对路径引用。
 * 采用标准 C++ POD 结构体定义（非 CANN 宏定义），便于 Host / Kernel 两侧复用同一份定义。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数）
    uint32_t tileNum;      // 每个核上总计算数据分块个数
};

#endif // ADD_CUSTOM_TILING_H
