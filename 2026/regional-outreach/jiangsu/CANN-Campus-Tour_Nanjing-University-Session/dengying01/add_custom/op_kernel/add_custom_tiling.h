/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 常量与数据结构（kernel 侧与 host 侧共用）
 *
 * 算子定义：
 *   - 名称：add_custom
 *   - 功能：z = x + y（逐元素加法）
 *   - shape：2 维 [N2, N1]
 *   - 数据类型：float16（__half）
 *   - 数据格式：ND（行主序连续存储，展平后总元素数 = N2 * N1）
 *
 * 本文件仅含纯 C/C++ 语法，不含 __aicore__、__gm__ 等 ASC 关键字，
 * 保证 host 侧与 kernel 侧均可安全包含。
 *
 * 适配自昇腾 Ascend C 官方样例 add_custom（CANN asc-tools 仓库）
 */

#pragma once

#include <cstdint>

// 单次搬运/处理的元素数（一个 tile 的大小）
// float16 为 2 字节/元素，8192 元素 = 16KB；
// x/y/z 3 个队列 x 双缓冲 x 16KB = 96KB，在 AI Core 192KB UB 容量之内
constexpr uint32_t TILE_LENGTH = 8192;
constexpr uint32_t DOUBLE_BUFFER = 2;

// Tiling 数据结构：host 侧计算、传给核函数的运行时参数
struct AddTilingData {
    uint32_t blockNum;        // 启动的 AI Core（block）数量
    uint64_t totalLength;     // 总元素数（N2 * N1）
    uint64_t numPerCore;      // 除最后一个 Core 外，每个 Core 处理的元素数（TILE_LENGTH 的整数倍）
    uint64_t tailNumLastCore; // 最后一个 Core 处理的元素数（余量）
};
