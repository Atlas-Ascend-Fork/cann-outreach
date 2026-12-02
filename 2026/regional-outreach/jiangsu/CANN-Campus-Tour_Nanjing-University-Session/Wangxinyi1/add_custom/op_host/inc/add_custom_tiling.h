/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构定义（host 侧 Tiling 与 device 侧 kernel 共享同一布局）
 *
 * 注意：字段顺序、名称与类型必须与 op_def JSON 中 tiling.data 的声明一一对应：
 *   1. totalSize - 张量元素总数（N2 * N1）
 *   2. blockNum  - 参与计算的 AI Core 数量
 *
 * op_kernel/inc 下保存了本文件的同一份副本，修改时两处需同步。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct TilingParams {
    int32_t totalSize;  // 元素总数
    int32_t blockNum;   // AI Core 数量
};

#endif  // ADD_CUSTOM_TILING_H
