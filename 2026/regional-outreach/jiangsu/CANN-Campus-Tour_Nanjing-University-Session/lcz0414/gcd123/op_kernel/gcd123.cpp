/**
 * @file gcd123.cpp
 *
 * Gcd123 算子 AscendC 核函数（AI Core 逐元素实现）。
 *
 * 语义（4D ND broadcast 逐元素）：
 *   out[i] = gcd( |round(self[i])| , |round(other[i])| )
 *
 * 实现要点：
 *   1. GCD 是整数运算：float16 先四舍五入取整（0.5 向远离零方向）、取绝对值，
 *      再做欧几里得辗转相除；零值自然处理：
 *      gcd(0, a) = gcd(a, 0) = |a|，gcd(0, 0) = 0；
 *      NaN 按 0 处理，±Inf 截断到 float16 最大值 65504。
 *   2. broadcast：对每个输出线性下标，先按 out shape 拆成 4 维下标
 *      (i4, i3, i2, i1)；输入某一维为 1 时，该维下标折叠为 0，
 *      即得到 self / other 各自的线性偏移。
 *   3. 多核切分：把输出展平区间 [0, totalLength) 均分到各核，且每核区间
 *      按 64 字节 DataCache 行（32 个 float16）对齐——GM 标量写经
 *      DataCache 脏行回写，不对齐会导致核间互相覆盖脏行。
 *
 * 性能说明：本核函数采用逐元素标量 GM 读/写，对任意 broadcast 形状均正确，
 * 实现最简单；超大张量可在不改变 tiling 约定的前提下改为
 * “DataCopy 分块搬运 + UB 流水线”实现以提升吞吐。
 */
#include "kernel_operator.h"

#include "../op_host/gcd123_tiling.h"

namespace {

using AscendC::GlobalTensor;
using AscendC::half;

// 一条 64 字节 DataCache 行对应的 float16 元素个数
constexpr uint64_t CACHE_LINE_HALVES = 32;

// 欧几里得算法（辗转相除）
__aicore__ inline uint32_t EuclidGcd(uint32_t a, uint32_t b)
{
    while (b != 0) {
        const uint32_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// float16 -> |四舍五入后的整数|（0.5 向远离零方向取整），对 NaN / Inf 稳健
__aicore__ inline uint32_t HalfToAbsInt(half value)
{
    const float fv = static_cast<float>(value);
    if (fv != fv) {
        return 0;  // NaN -> 0
    }
    const float mag = (fv < 0.0f) ? -fv : fv;
    if (mag > 65504.0f) {
        return 65504;  // +/-Inf -> float16 最大值
    }
    // float16 最大值 65504，远在 int32 表示范围内
    const float rounded = (fv >= 0.0f) ? (fv + 0.5f) : (fv - 0.5f);
    const int32_t iv = static_cast<int32_t>(rounded);
    return (iv < 0) ? static_cast<uint32_t>(-iv) : static_cast<uint32_t>(iv);
}

// 计算 4D shape（n[0]=N4, n[1]=N3, n[2]=N2, n[3]=N1）的行主序步长
__aicore__ inline void FillStrides(const uint32_t n[4], uint64_t s[4])
{
    s[3] = 1;
    s[2] = static_cast<uint64_t>(n[3]);
    s[1] = s[2] * static_cast<uint64_t>(n[2]);
    s[0] = s[1] * static_cast<uint64_t>(n[1]);
}

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    // 初始化：解析 tiling、计算步长与每核负责的输出区间
    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                const optiling::Gcd123TilingData &tiling)
    {
        const uint64_t totalLength = tiling.totalLength;

        this->selfN[0] = tiling.selfN4;
        this->selfN[1] = tiling.selfN3;
        this->selfN[2] = tiling.selfN2;
        this->selfN[3] = tiling.selfN1;
        this->otherN[0] = tiling.otherN4;
        this->otherN[1] = tiling.otherN3;
        this->otherN[2] = tiling.otherN2;
        this->otherN[3] = tiling.otherN1;
        const uint32_t outN[4] = {tiling.outN4, tiling.outN3, tiling.outN2, tiling.outN1};

        FillStrides(this->selfN, this->selfStrides);
        FillStrides(this->otherN, this->otherStrides);
        FillStrides(outN, this->outStrides);

        // 展平输出按核均分，每核区间对齐到 DataCache 行
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        uint64_t blockLength = (totalLength + blockNum - 1) / blockNum;
        blockLength = (blockLength + CACHE_LINE_HALVES - 1) / CACHE_LINE_HALVES * CACHE_LINE_HALVES;
        this->blockStart = blockIdx * blockLength;
        this->blockEnd = this->blockStart + blockLength;
        if (this->blockEnd > totalLength) {
            this->blockEnd = totalLength;
        }
        if (this->blockStart > totalLength) {
            this->blockStart = totalLength;  // 本核空闲
        }

        selfGm.SetGlobalBuffer((__gm__ half *)self);
        otherGm.SetGlobalBuffer((__gm__ half *)other);
        outGm.SetGlobalBuffer((__gm__ half *)out);
    }

    // 主循环：遍历本核负责的输出线性下标，逐元素完成 broadcast 映射 + GCD
    __aicore__ inline void Process()
    {
        for (uint64_t lin = this->blockStart; lin < this->blockEnd; ++lin) {
            // 1) 输出线性下标 -> 4 维下标 (i4, i3, i2, i1)
            uint64_t i4 = lin / this->outStrides[0];
            uint64_t r = lin % this->outStrides[0];
            uint64_t i3 = r / this->outStrides[1];
            r = r % this->outStrides[1];
            uint64_t i2 = r / this->outStrides[2];
            uint64_t i1 = r % this->outStrides[2];

            // 2) broadcast 映射：输入某一维为 1 时，该维下标折叠为 0
            uint64_t selfIdx = 0;
            uint64_t otherIdx = 0;
            if (this->selfN[0] > 1) { selfIdx += i4 * this->selfStrides[0]; }
            if (this->selfN[1] > 1) { selfIdx += i3 * this->selfStrides[1]; }
            if (this->selfN[2] > 1) { selfIdx += i2 * this->selfStrides[2]; }
            if (this->selfN[3] > 1) { selfIdx += i1 * this->selfStrides[3]; }
            if (this->otherN[0] > 1) { otherIdx += i4 * this->otherStrides[0]; }
            if (this->otherN[1] > 1) { otherIdx += i3 * this->otherStrides[1]; }
            if (this->otherN[2] > 1) { otherIdx += i2 * this->otherStrides[2]; }
            if (this->otherN[3] > 1) { otherIdx += i1 * this->otherStrides[3]; }

            // 3) 读入两个输入 -> GCD -> 写回输出
            const uint32_t sv = HalfToAbsInt(this->selfGm.GetValue(selfIdx));
            const uint32_t ov = HalfToAbsInt(this->otherGm.GetValue(otherIdx));
            this->outGm.SetValue(lin, static_cast<half>(EuclidGcd(sv, ov)));
        }
    }

private:
    uint64_t outStrides[4];    // out 的行主序步长
    uint64_t selfStrides[4];   // self 的行主序步长
    uint64_t otherStrides[4];  // other 的行主序步长
    uint32_t selfN[4];         // self 4D shape [N4, N3, N2, N1]
    uint32_t otherN[4];        // other 4D shape [N4, N3, N2, N1]
    uint64_t blockStart;       // 本核输出区间起始下标
    uint64_t blockEnd;         // 本核输出区间结束下标（开区间）
    GlobalTensor<half> selfGm;
    GlobalTensor<half> otherGm;
    GlobalTensor<half> outGm;
};

}  // namespace

// 核函数入口：参数顺序固定为「输入、输出、workspace、tiling」
extern "C" __global__ __aicore__ void
gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);

    KernelGcd123 op;
    op.Init(self, other, out, tilingData);
    op.Process();
}
