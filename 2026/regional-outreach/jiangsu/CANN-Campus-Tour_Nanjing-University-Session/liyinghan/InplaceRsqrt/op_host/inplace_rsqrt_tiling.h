/*!
 * \file inplace_rsqrt_tiling.h
 * \brief InplaceRsqrt host 侧 Tiling 数据结构
 */
#ifndef INPLACE_RSQRT_TILING_H
#define INPLACE_RSQRT_TILING_H

#include <cstdint>

#include "kernel_tiling/kernel_tiling.h"

/**
 * TilingData：host 计算、device 使用
 *   totalNum    全局元素总数（N4 * N3 * N2 * N1）
 *   blockFactor 每个 AI Core 负责的元素数
 *   ubFactor    每个 AI Core 单次处理（一个 UB 块）的元素数
 */
struct InplaceRsqrtTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
};

/** tiling 解析阶段使用的编译信息（本算子无额外编译信息） */
struct InplaceRsqrtCompileInfo {
};

constexpr int64_t INPLACE_RSQRT_TYPE_SIZE = 2;      // float16 = 2 字节
constexpr int64_t INPLACE_RSQRT_ALIGN_BYTES = 32;   // DMA 对齐 32B

#endif  // INPLACE_RSQRT_TILING_H
