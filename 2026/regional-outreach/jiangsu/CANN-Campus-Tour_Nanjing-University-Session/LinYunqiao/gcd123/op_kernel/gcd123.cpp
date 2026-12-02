/**
 * @file gcd123.cpp
 * @brief gcd123 算子 Kernel 侧实现（AscendC）
 *
 * 功能: out = gcd(self, other)，逐元素求最大公约数
 * - self、other 满足 Broadcast 关系，out shape 为 Broadcast 后的 shape
 * - float16 元素转为整数后使用欧几里得辗转相除法计算，结果回写 float16
 *
 * 实现说明:
 *   由于存在 Broadcast，每个输出元素对应的 self/other 地址需要按步长重新计算，
 *   因此采用逐元素标量处理：GM -> UB(DataCopy, 1 个元素) -> 标量求 GCD -> GM。
 *   多核并行: Tiling 已将输出元素总数均匀切分到各 AI Core。
 */
#include "kernel_operator.h"

#include "gcd123_tiling.h"

using namespace AscendC;

namespace {
constexpr uint32_t FP16_SIZE = 2;  // float16 字节数
}  // namespace

/**
 * @brief 标量求最大公约数（欧几里得辗转相除法）
 * @param a 整数 a
 * @param b 整数 b
 * @return gcd(a, b)
 */
__aicore__ inline int32_t GcdInt(int32_t a, int32_t b)
{
    if (a < 0) {
        a = -a;
    }
    if (b < 0) {
        b = -b;
    }
    while (b != 0) {
        int32_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

extern "C" __global__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out)
{
    // UB 缓冲区: self/other 各 1 个元素 + 计算结果
    __shared__ __align__(32) TAddr<float16> selfUb[1];
    __shared__ __align__(32) TAddr<float16> otherUb[1];
    __shared__ __align__(32) TAddr<float16> outUb[1];

    // ---------- 1. 读取 Tiling 数据 ----------
    TilingGcd123 tiling;
    GetTiling(&tiling);

    const uint32_t coreId = GetBlockIdx();

    // ---------- 2. 计算本 Core 的处理区间 [start, start + count) ----------
    const uint64_t start = static_cast<uint64_t>(coreId) * tiling.perCoreCount;
    uint64_t count = tiling.perCoreCount;
    if (coreId == tiling.blockNum - 1) {
        count = tiling.lastCoreCount;
    }
    if (count == 0 || start >= tiling.outTotalCount) {
        return;
    }

    const uint32_t n3n2n1 = tiling.outShape[1] * tiling.outShape[2] * tiling.outShape[3];
    const uint32_t n2n1 = tiling.outShape[2] * tiling.outShape[3];

    // ---------- 3. 逐元素 Broadcast 计算 ----------
    for (uint64_t idx = start; idx < start + count && idx < tiling.outTotalCount; ++idx) {
        // 3.1 解码 4 维下标 [d4, d3, d2, d1]
        uint64_t remainder = idx;
        const uint32_t d0 = static_cast<uint32_t>(remainder / n3n2n1);
        remainder %= n3n2n1;
        const uint32_t d1 = static_cast<uint32_t>(remainder / n2n1);
        remainder %= n2n1;
        const uint32_t d2 = static_cast<uint32_t>(remainder / tiling.outShape[3]);
        const uint32_t d3 = static_cast<uint32_t>(remainder % tiling.outShape[3]);

        // 3.2 按步长计算 self/other 的元素偏移（Broadcast 维步长为 0）
        const int64_t selfOffset = static_cast<int64_t>(d0) * tiling.selfStride[0] +
                                   static_cast<int64_t>(d1) * tiling.selfStride[1] +
                                   static_cast<int64_t>(d2) * tiling.selfStride[2] +
                                   static_cast<int64_t>(d3) * tiling.selfStride[3];
        const int64_t otherOffset = static_cast<int64_t>(d0) * tiling.otherStride[0] +
                                    static_cast<int64_t>(d1) * tiling.otherStride[1] +
                                    static_cast<int64_t>(d2) * tiling.otherStride[2] +
                                    static_cast<int64_t>(d3) * tiling.otherStride[3];

        // 3.3 标量搬运: GM -> UB（各 1 个元素）
        DataCopy(selfUb, self + static_cast<uint64_t>(selfOffset) * FP16_SIZE, 1);
        DataCopy(otherUb, other + static_cast<uint64_t>(otherOffset) * FP16_SIZE, 1);
        PipeBarrier<QueId::QUE1>();

        // 3.4 标量求最大公约数并写回 UB
        const int32_t a = static_cast<int32_t>(static_cast<float16>(selfUb[0]));
        const int32_t b = static_cast<int32_t>(static_cast<float16>(otherUb[0]));
        outUb[0] = static_cast<float16>(GcdInt(a, b));

        // 3.5 结果写回 GM
        const uint64_t outOffsetBytes = idx * FP16_SIZE;
        PipeBarrier<QueId::QUE0>();
        DataCopy(out + outOffsetBytes, outUb, 1);
    }
}
