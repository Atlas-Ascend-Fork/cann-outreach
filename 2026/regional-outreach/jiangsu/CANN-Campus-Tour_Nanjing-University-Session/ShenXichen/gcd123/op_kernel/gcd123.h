/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * All rights reserved.
 * This file is a part of the CANN Open Source Software.
 *
 * 文件功能:
 *   gcd123 算子 Kernel 侧实现(AscendC, AI Core)。
 *
 * 功能:
 *   out[i] = gcd(self[i], other[i])
 *   - self 与 other 按 4 维 Broadcast 规则参与逐元素计算,
 *     广播维度通过"有效步长"(该维步长为 0)定位元素;
 *   - 输入输出均为 float16。float16 值先按截断取整(转 int32),
 *     再取绝对值后用欧几里得辗转相除法求最大公约数,
 *     结果转回 float16 写出。
 *   - 边界约定: gcd(0, 0) = 0; gcd(a, 0) = |a|。
 */

#include "kernel_operator.h"

#include "gcd123_tiling.h"

using namespace AscendC;

namespace {

// 最大公约数(欧几里得辗转相除算法), 在整数域计算
template <typename T, typename TInt>
__aicore__ inline T GcdScalar(T a, T b)
{
    TInt x = static_cast<TInt>(static_cast<float>(a));
    TInt y = static_cast<TInt>(static_cast<float>(b));
    if (x < 0) {
        x = -x;
    }
    if (y < 0) {
        y = -y;
    }
    while (y != 0) {
        TInt t = x % y;
        x = y;
        y = t;
    }
    return static_cast<T>(x);
}

// 逐元素 Broadcast GCD:
// 对输出 4 维索引 (i0, i1, i2, i3) 遍历, 用有效步长分别定位 self/other 中
// 对应元素(广播维步长为 0, 自然重复读取), 计算结果写入输出张量。
template <typename T, typename TInt>
__aicore__ inline void Gcd123Compute(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                     const gcd123::Gcd123TilingData *tiling)
{
    __gm__ T *selfGm = self;
    __gm__ T *otherGm = other;
    __gm__ T *outGm = out;

    const uint32_t n4 = tiling->outShape.dim0;
    const uint32_t n3 = tiling->outShape.dim1;
    const uint32_t n2 = tiling->outShape.dim2;
    const uint32_t n1 = tiling->outShape.dim3;

    const uint32_t s0 = tiling->selfStride[0];
    const uint32_t s1 = tiling->selfStride[1];
    const uint32_t s2 = tiling->selfStride[2];
    const uint32_t s3 = tiling->selfStride[3];
    const uint32_t o0 = tiling->otherStride[0];
    const uint32_t o1 = tiling->otherStride[1];
    const uint32_t o2 = tiling->otherStride[2];
    const uint32_t o3 = tiling->otherStride[3];

    const uint64_t outPlane = static_cast<uint64_t>(n2) * n1;
    const uint64_t outRow = static_cast<uint64_t>(n1);
    const uint64_t outSlice = static_cast<uint64_t>(n3) * outPlane;

    for (uint32_t i0 = 0; i0 < n4; ++i0) {
        for (uint32_t i1 = 0; i1 < n3; ++i1) {
            for (uint32_t i2 = 0; i2 < n2; ++i2) {
                uint64_t selfIdx = static_cast<uint64_t>(i0) * s0 + static_cast<uint64_t>(i1) * s1 +
                                   static_cast<uint64_t>(i2) * s2;
                uint64_t otherIdx = static_cast<uint64_t>(i0) * o0 + static_cast<uint64_t>(i1) * o1 +
                                    static_cast<uint64_t>(i2) * o2;
                uint64_t outIdx = static_cast<uint64_t>(i0) * outSlice + static_cast<uint64_t>(i1) * outPlane +
                                  static_cast<uint64_t>(i2) * outRow;
                for (uint32_t i3 = 0; i3 < n1; ++i3) {
                    outGm[outIdx] = GcdScalar<T, TInt>(selfGm[selfIdx], otherGm[otherIdx]);
                    selfIdx += s3;
                    otherIdx += o3;
                    outIdx += 1;
                }
            }
        }
    }
}

}  // namespace

// 算子入口。
// self / other / out 为编译器根据算子定义自动生成的输入输出张量 GM 指针,
// 其名称与 op_host/gcd123.cpp 中声明的输入输出参数名保持一致。
extern "C" __aicore__ void gcd123()
{
    gcd123::Gcd123TilingData *tiling = GetTilingParam<gcd123::Gcd123TilingData>(TILING_DEFAULT_KEY);
    Gcd123Compute<half, int32_t>(self, other, out, tiling);
}
