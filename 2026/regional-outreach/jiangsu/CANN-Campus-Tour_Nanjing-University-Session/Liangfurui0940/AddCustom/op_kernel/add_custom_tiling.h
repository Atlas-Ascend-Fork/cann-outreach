/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构，供 Host 侧与 Kernel 侧共同引用。
 *
 * add_custom 对两个输入张量 x、y 执行逐元素加法，输出 z = x + y。
 * - 数据类型：float16
 * - 数据格式：ND（连续排布）
 * - Shape：2 维 [N2, N1]，Kernel 侧按总元素数（一维）展开计算
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数，= N2 * N1）
    uint32_t tileNum;      // 单核将数据划分成的分块数量
};
#endif // ADD_CUSTOM_TILING_H
