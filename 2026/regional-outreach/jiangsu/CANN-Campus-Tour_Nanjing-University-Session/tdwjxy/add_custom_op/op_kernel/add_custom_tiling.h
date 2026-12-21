/**
 * \file add_custom_tiling.h
 * \brief add_custom 算子 Tiling 数据结构，Host 侧（TilingFunc）与 Kernel 侧共享。
 *
 * 依据 CANN 官方文档《使用标准C++语法定义Tiling结构体》：
 * Tiling 结构体头文件需放在 op_kernel 目录下，供在线编译打包使用。
 * 该结构体为 POD 类型，Host 侧通过 GetTilingData<AddCustomTilingData>() 赋值，
 * Kernel 侧通过 REGISTER_TILING_DEFAULT + GET_TILING_DATA 解析。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 输入张量 x 的总元素数（N2 * N1）
    uint32_t tileLength;     // 核内每次搬移/计算的块长度（元素数），与 Kernel 侧 TILE_LENGTH 对应
};

#endif  // ADD_CUSTOM_TILING_H
