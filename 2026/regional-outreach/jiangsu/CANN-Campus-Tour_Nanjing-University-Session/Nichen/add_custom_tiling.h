/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子 tiling 数据结构定义（主机侧 tiling 与设备侧 kernel 共享）
 *
 * 算子功能：z = x + y（逐元素加法）
 *  - 输入 x、y 与输出 z 均为 2 维张量 [N2, N1]
 *  - 数据类型：float16 (half)
 *  - 数据格式：ND
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "tiling.h"
#include "pump.h"

using namespace AscendC;

// 每个向量块最多处理的元素个数（half 下 2048*2B = 4KB，UB 安全）
constexpr uint32_t ADD_CUSTOM_VECTOR_MAX = 2048;
// 每个核心分块最多处理的元素个数
constexpr uint32_t ADD_CUSTOM_BLOCK_ELEM = 4096;
// 最大分块数（不超过 AI Core 数）
constexpr uint32_t ADD_CUSTOM_MAX_BLOCK = 32;

/**
 * @brief add_custom 算子 tiling 数据
 *
 * 将 [N2, N1] 展平为一维序列（totalLen = N2 * N1），
 * 再按核心切成 blockNum 块；每块记录起始偏移 dataOffset 与长度 dataLen（单位：元素）。
 */
struct __attribute__((packed)) AddCustomTilingData : public TilingData {
    int32_t blockNum;                            // 分块数（= 实际使用的核心数）
    uint32_t dataLen[ADD_CUSTOM_MAX_BLOCK];      // 每块元素个数
    uint32_t dataOffset[ADD_CUSTOM_MAX_BLOCK];   // 每块在一维序列中的起始偏移（元素）
};

#endif  // ADD_CUSTOM_TILING_H
