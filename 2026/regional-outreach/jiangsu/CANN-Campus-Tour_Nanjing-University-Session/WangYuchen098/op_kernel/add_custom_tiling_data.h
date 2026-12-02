/**
 * @file add_custom_tiling_data.h
 * @brief AddCustom 算子的 TilingData 结构定义（Host 与 Kernel 共享）
 *
 * 本文件只包含纯 C/C++ 语法（不含 __aicore__ / __gm__ 等 Ascend C 关键字），
 * 因此可以同时被 op_host 侧的 tiling 计算和 op_kernel 侧的核函数包含。
 *
 * 【布局约定】Host 侧按本结构逐字段填充，Kernel 侧按同一块内存反解，
 *            因此字段的顺序与类型必须严格一致；新增字段只能追加到末尾。
 */

#ifndef ADD_CUSTOM_TILING_DATA_H
#define ADD_CUSTOM_TILING_DATA_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;   // 元素总数 = N2 * N1（张量按 ND 连续排布，逐元素加法与维度划分无关）
    uint32_t dim0;          // 第 0 维长度 N2，仅用于问题定位，Kernel 侧不参与计算
    uint32_t dim1;          // 第 1 维长度 N1，仅用于问题定位，Kernel 侧不参与计算
    uint32_t blockLength;   // 每个核负责的元素数（已按 32B 向上对齐，末核实际数据可能不足）
    uint32_t tileLength;    // 单次搬运 / 计算的元素数（32B 对齐，且不超过单核处理量）
    uint32_t tileNum;       // 单核内循环次数 = ceil(blockLength / tileLength)
};

#endif  // ADD_CUSTOM_TILING_DATA_H
