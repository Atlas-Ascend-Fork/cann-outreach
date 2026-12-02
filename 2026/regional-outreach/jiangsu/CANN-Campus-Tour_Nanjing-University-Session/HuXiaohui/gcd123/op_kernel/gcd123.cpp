/**
 * @file gcd123.cpp
 * @brief Gcd123 算子 Kernel 侧实现（AscendC）
 *
 * 对 self 与 other 按 broadcast 规则逐元素求最大公约数（Euclid 辗转相除），
 * 结果写入 out。数据以 float16 存储，语义上要求元素为整数值
 * （先转换为 int32 参与 GCD 计算，再把结果转回 float16 输出）。
 *
 * 实现说明：
 * - Tiling 已按 AI Core 数将输出元素均分，每核处理一段连续的一维区间；
 * - 对每个输出元素将一维下标还原为 4 维下标 [n4, n3, n2, n1]，
 *   再按 broadcast 规则映射到 self / other 的线性偏移并从 GlobalMemory 读取；
 * - 形状为 1 的维度固定取下标 0，实现广播。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#include "gcd123_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t GCD123_DIM_NUM = 4;

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                const Gcd123TilingData &tilingData, uint32_t blockIdx)
    {
        selfGm.SetGlobalBuffer((__gm__ half *)self);
        otherGm.SetGlobalBuffer((__gm__ half *)other);
        outGm.SetGlobalBuffer((__gm__ half *)out);

        for (uint32_t d = 0; d < GCD123_DIM_NUM; ++d) {
            outShape[d] = tilingData.outShape[d];
            selfShape[d] = tilingData.selfShape[d];
            otherShape[d] = tilingData.otherShape[d];
        }

        // 行主序步长：stride[d] = stride[d + 1] * shape[d + 1]，最低维步长为 1
        selfStride[GCD123_DIM_NUM - 1] = 1;
        otherStride[GCD123_DIM_NUM - 1] = 1;
        for (int32_t d = GCD123_DIM_NUM - 2; d >= 0; --d) {
            selfStride[d] = selfStride[d + 1] * selfShape[d + 1];
            otherStride[d] = otherStride[d + 1] * otherShape[d + 1];
        }

        // 按 blockDims 均分输出元素，前 remain 个核各多承担 1 个元素
        uint32_t coreNum = tilingData.blockDims;
        uint64_t perCore = tilingData.totalNum / coreNum;
        uint64_t remain = tilingData.totalNum % coreNum;
        startIdx = blockIdx * perCore + (blockIdx < remain ? blockIdx : remain);
        taskNum = perCore + (blockIdx < remain ? 1U : 0U);
    }

    __aicore__ inline void Process()
    {
        for (uint64_t i = 0; i < taskNum; ++i) {
            ComputeOne(startIdx + i);
        }
    }

private:
    __aicore__ inline int32_t GcdInt(int32_t a, int32_t b) const
    {
        if (a < 0) {
            a = -a;
        }
        if (b < 0) {
            b = -b;
        }
        // gcd(0, x) = x，gcd(0, 0) = 0
        while (b != 0) {
            int32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    __aicore__ inline void ComputeOne(uint64_t outOffset)
    {
        // 一维输出下标 -> 4 维下标 [n4, n3, n2, n1]
        uint64_t idx[GCD123_DIM_NUM];
        uint64_t t = outOffset;
        for (int32_t d = GCD123_DIM_NUM - 1; d >= 0; --d) {
            idx[d] = t % outShape[d];
            t /= outShape[d];
        }

        // broadcast 映射：形状为 1 的维度取下标 0
        uint64_t selfOffset = 0;
        uint64_t otherOffset = 0;
        for (uint32_t d = 0; d < GCD123_DIM_NUM; ++d) {
            if (selfShape[d] > 1) {
                selfOffset += idx[d] * selfStride[d];
            }
            if (otherShape[d] > 1) {
                otherOffset += idx[d] * otherStride[d];
            }
        }

        half selfVal = selfGm.GetValue(selfOffset);
        half otherVal = otherGm.GetValue(otherOffset);
        int32_t a = static_cast<int32_t>(static_cast<float>(selfVal));
        int32_t b = static_cast<int32_t>(static_cast<float>(otherVal));
        int32_t g = GcdInt(a, b);
        outGm.SetValue(outOffset, static_cast<half>(static_cast<float>(g)));
    }

    GlobalTensor<half> selfGm;
    GlobalTensor<half> otherGm;
    GlobalTensor<half> outGm;
    uint64_t outShape[GCD123_DIM_NUM];
    uint64_t selfShape[GCD123_DIM_NUM];
    uint64_t otherShape[GCD123_DIM_NUM];
    uint64_t selfStride[GCD123_DIM_NUM];
    uint64_t otherStride[GCD123_DIM_NUM];
    uint64_t startIdx;
    uint64_t taskNum;
};

} // namespace

/**
 * 算子入口：2 输入（self/other）、1 输出（out）+ tiling 指针
 */
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, tilingData, GetBlockIdx());
    op.Process();
}
