/**
 * @file gcd123_tiling.h
 * @brief gcd123 算子 Kernel 侧 Tiling 数据读取
 *
 * 注意：本文件中 Gcd123TilingData 的字段顺序必须与 Host 侧
 * op_host/gcd123_tiling.h 中 BEGIN_TILING_DATA_DEF 注册的字段顺序严格一致
 * （二者均以 gcd123_math.h 中的 POD 布局为准）。
 */
#ifndef GCD123_KERNEL_TILING_H
#define GCD123_KERNEL_TILING_H

#include "kernel_operator.h"
#include "../gcd123_math.h"

/**
 * 读取 Host 侧序列化传入的 tiling 数据（tiling 入参为 GM 上原始字节流，
 * 布局为 Gcd123TilingData POD）。逐字段拷贝，避免对 __gm__ 结构体整体赋值。
 *
 * 用法（见 gcd123_kernel.cpp 核函数入口）：
 *   Gcd123TilingData tilingData = {};
 *   GET_GCD123_TILING_DATA(tilingData, tiling);
 */
#define GET_GCD123_TILING_DATA(tilingData, tilingPointer)                                \
    do {                                                                                  \
        const __gm__ Gcd123TilingData *gcd123TilingPtr =                                  \
            reinterpret_cast<const __gm__ Gcd123TilingData *>(tilingPointer);             \
        (tilingData).outSize = gcd123TilingPtr->outSize;                                  \
        (tilingData).outN1 = gcd123TilingPtr->outN1;                                      \
        (tilingData).outN2 = gcd123TilingPtr->outN2;                                      \
        (tilingData).outN3 = gcd123TilingPtr->outN3;                                      \
        (tilingData).outN4 = gcd123TilingPtr->outN4;                                      \
        (tilingData).selfN1 = gcd123TilingPtr->selfN1;                                    \
        (tilingData).selfN2 = gcd123TilingPtr->selfN2;                                    \
        (tilingData).selfN3 = gcd123TilingPtr->selfN3;                                    \
        (tilingData).selfN4 = gcd123TilingPtr->selfN4;                                    \
        (tilingData).otherN1 = gcd123TilingPtr->otherN1;                                  \
        (tilingData).otherN2 = gcd123TilingPtr->otherN2;                                  \
        (tilingData).otherN3 = gcd123TilingPtr->otherN3;                                  \
        (tilingData).otherN4 = gcd123TilingPtr->otherN4;                                  \
    } while (0)

#endif /* GCD123_KERNEL_TILING_H */
