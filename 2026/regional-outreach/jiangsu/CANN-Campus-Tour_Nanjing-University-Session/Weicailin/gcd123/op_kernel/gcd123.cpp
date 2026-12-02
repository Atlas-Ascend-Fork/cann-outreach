/**
 * @file gcd123.cpp
 *
 * Gcd123 算子 AscendC 核函数（kernel 侧实现）。
 *
 * 语义：对 4 维 ND broadcast 逐元素计算
 *   out[i] = gcd(round|self[i]|, round|other[i]|)
 *
 * self / other 为 float16。GCD 是整数运算：每个 half 值先取绝对值、
 * 四舍五入（0.5 远离零方向）为整数，再做欧几里得辗转相除，结果以
 * float16 写回。零值自然处理：
 *   gcd(0, a) == gcd(a, 0) == |a|,  gcd(0, 0) == 0
 * NaN 输入按 0 处理；±Inf 截断到 float16 最大值 65504。
 *
 * 并行化：
 *   - 输出展平后的线性区间 [0, totalLength) 在各 AI Core 间均匀切分，
 *     每个核的输出区间按 64 字节 DataCache 行（32 个 float16）对齐。
 *     原因：GM 标量写（GlobalTensor::SetValue）经 DataCache 回写，
 *     脏行粒度为 64B；两个核写同一 CacheLine 会互相覆盖脏副本。
 *   - 对每个输出线性下标先按 outShape 行主序 stride 拆成 4 维下标
 *     (i4, i3, i2, i1)，再按 broadcast 关系映射到 self/other 的线性
 *     下标（输入某维为 1 时该维下标折叠为 0）。
 */
#include "kernel_operator.h"

#include "gcd123_tiling.h"

namespace {

// 64 字节 DataCache 行对应的 float16 元素个数。
constexpr uint64_t HALF_CACHE_LINE_ELEMS = 32;

// 欧几里得辗转相除求最大公约数。
__aicore__ inline uint32_t EuclidGcd(uint32_t a, uint32_t b)
{
    while (b != 0) {
        const uint32_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// float16 -> |round(value)|（uint32_t）。对 NaN/Inf 输入保持健壮：
//   NaN  -> 0
//   ±Inf -> 65504（float16 最大值）
__aicore__ inline uint32_t HalfToAbsInt(half value)
{
    const float fv = static_cast<float>(value);
    if (fv != fv) {
        return 0; // NaN
    }
    const float mag = (fv < 0.0f) ? -fv : fv;
    if (mag > 65504.0f) {
        return 65504; // ±Inf 截断
    }
    // 四舍五入（0.5 远离零方向）；float16 最大值 65504 远在 int32 范围内。
    const float rounded = (fv >= 0.0f) ? (fv + 0.5f) : (fv - 0.5f);
    const int32_t iv = static_cast<int32_t>(rounded);
    return (iv < 0) ? static_cast<uint32_t>(-iv) : static_cast<uint32_t>(iv);
}

// 4 维形状 [n0, n1, n2, n3] 的行主序 stride：s[3]=1, s[2]=n3, ...
__aicore__ inline void FillStrides(const uint32_t n[4], uint64_t s[4])
{
    s[3] = 1;
    s[2] = static_cast<uint64_t>(n[3]);
    s[1] = s[2] * static_cast<uint64_t>(n[2]);
    s[0] = s[1] * static_cast<uint64_t>(n[1]);
}

struct KernelGcd123 {
    uint64_t outStrides[4];   // 输出形状行主序 stride
    uint64_t selfStrides[4];  // self 形状行主序 stride
    uint64_t otherStrides[4]; // other 形状行主序 stride
    uint32_t selfN[4];
    uint32_t otherN[4];
    uint64_t blockStart; // 本核负责的输出线性区间 [blockStart, blockEnd)
    uint64_t blockEnd;

    AscendC::GlobalTensor<half> selfGm;
    AscendC::GlobalTensor<half> otherGm;
    AscendC::GlobalTensor<half> outGm;

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                const optiling::Gcd123TilingData &tiling)
    {
        const uint64_t totalLength = tiling.totalLength;

        selfN[0] = tiling.selfN4;
        selfN[1] = tiling.selfN3;
        selfN[2] = tiling.selfN2;
        selfN[3] = tiling.selfN1;
        otherN[0] = tiling.otherN4;
        otherN[1] = tiling.otherN3;
        otherN[2] = tiling.otherN2;
        otherN[3] = tiling.otherN1;
        const uint32_t outN[4] = {tiling.outN4, tiling.outN3, tiling.outN2, tiling.outN1};

        FillStrides(selfN, selfStrides);
        FillStrides(otherN, otherStrides);
        FillStrides(outN, outStrides);

        // 均匀切分并对齐到 64B DataCache 行（见文件头说明）。
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        uint64_t blockLength = (totalLength + blockNum - 1) / blockNum;
        blockLength = (blockLength + HALF_CACHE_LINE_ELEMS - 1) / HALF_CACHE_LINE_ELEMS *
                      HALF_CACHE_LINE_ELEMS;
        this->blockStart = static_cast<uint64_t>(blockIdx) * blockLength;
        this->blockEnd = this->blockStart + blockLength;
        if (this->blockEnd > totalLength) {
            this->blockEnd = totalLength;
        }
        if (this->blockStart > totalLength) {
            this->blockStart = totalLength;
        }

        selfGm.SetGlobalBuffer((__gm__ half *)self);
        otherGm.SetGlobalBuffer((__gm__ half *)other);
        outGm.SetGlobalBuffer((__gm__ half *)out);
    }

    __aicore__ inline void Process()
    {
        const uint64_t s0 = outStrides[0];
        const uint64_t s1 = outStrides[1];
        const uint64_t s2 = outStrides[2];
        for (uint64_t lin = this->blockStart; lin < this->blockEnd; ++lin) {
            // 输出线性下标 -> 4 维下标 (i4, i3, i2, i1)。
            uint64_t i4 = lin / s0;
            uint64_t r = lin % s0;
            uint64_t i3 = r / s1;
            r = r % s1;
            uint64_t i2 = r / s2;
            uint64_t i1 = r % s2;

            // broadcast 映射：输入某维为 1 时该维下标折叠为 0。
            uint64_t selfIdx = 0;
            uint64_t otherIdx = 0;
            if (this->selfN[0] > 1) {
                selfIdx += i4 * this->selfStrides[0];
            }
            if (this->selfN[1] > 1) {
                selfIdx += i3 * this->selfStrides[1];
            }
            if (this->selfN[2] > 1) {
                selfIdx += i2 * this->selfStrides[2];
            }
            if (this->selfN[3] > 1) {
                selfIdx += i1 * this->selfStrides[3];
            }
            if (this->otherN[0] > 1) {
                otherIdx += i4 * this->otherStrides[0];
            }
            if (this->otherN[1] > 1) {
                otherIdx += i3 * this->otherStrides[1];
            }
            if (this->otherN[2] > 1) {
                otherIdx += i2 * this->otherStrides[2];
            }
            if (this->otherN[3] > 1) {
                otherIdx += i1 * this->otherStrides[3];
            }

            const uint32_t sv = HalfToAbsInt(this->selfGm.GetValue(selfIdx));
            const uint32_t ov = HalfToAbsInt(this->otherGm.GetValue(otherIdx));
            const uint32_t g = EuclidGcd(sv, ov);
            this->outGm.SetValue(lin, static_cast<half>(g));
        }
    }
};

} // namespace

extern "C" __global__ __aicore__ void
gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tiling_data, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, tiling_data);
    op.Process();
}
