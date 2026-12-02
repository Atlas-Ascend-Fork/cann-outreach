/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子 Tiling 数据结构定义（Host 侧与 Kernel 侧共享引用）
 *
 * Tiling 数据结构负责把 Host 侧的调度信息传递到设备侧：
 *   - totalLength : 总计算数据量（x / y / z 的总元素个数）；
 *   - tileNum     : 每个 AI Core 的数据分块数量
 *                   （每核数据再按双缓冲划分后的总块数）。
 *
 * Host 侧 TilingFunc（见 add_custom.cpp）写入上述两个字段，
 * Kernel 侧通过 REGISTER_TILING_DEFAULT / GET_TILING_DATA 反序列化读取。
 *
 * Tiling 策略（必须与 Kernel 侧常量配套）：
 *   totalLength = NUM_BLOCKS * (tileNum * BUFFER_NUM * STATIC_TILE_LENGTH)
 *               = 8 * (8 * 2 * 128) = 16384
 * 即输入张量总元素个数需为 16384，如 shape [8, 2048]、[64, 256]、[16, 1024]。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（总元素个数）
    uint32_t tileNum;      // 每个 AI Core 的数据分块数量
};

#endif  // ADD_CUSTOM_TILING_H
