/*
 * gcd123 算子 Kernel 侧实现（AscendC）
 * 功能：对两个 float16 输入（4 维 ND，满足 Broadcast 关系）按元素求最大公约数，
 *       输出 Shape 为 self 与 other Broadcast 后的 4 维 Shape。
 * 说明：float16 中存储的为整数值（如 12.0、18.0），内部转为 int32 做欧几里得辗转相除。
 */
#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t DIM_NUM = 4;

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                uint32_t totalLen, uint32_t perCoreNum,
                                uint32_t selfNumel, uint32_t otherNumel,
                                const uint32_t dimSelf[DIM_NUM],
                                const uint32_t dimOther[DIM_NUM],
                                const uint32_t dimOut[DIM_NUM])
    {
        selfGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(self));
        otherGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(other));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out));

        this->totalLen = totalLen;
        this->selfNumel = selfNumel;
        this->otherNumel = otherNumel;
        for (uint32_t i = 0; i < DIM_NUM; i++) {
            this->dimSelf[i] = dimSelf[i];
            this->dimOther[i] = dimOther[i];
            this->dimOut[i] = dimOut[i];
        }

        // 输出 4D 连续 ND 的各维步长
        strideOut[DIM_NUM - 1] = 1;
        for (int32_t i = static_cast<int32_t>(DIM_NUM) - 2; i >= 0; i--) {
            strideOut[i] = strideOut[i + 1] * dimOut[i + 1];
        }
        // 输入步长：broadcast 维（输入该维为 1 且输出该维大于 1）步长为 0
        for (uint32_t d = 0; d < DIM_NUM; d++) {
            uint32_t s = 1;
            for (uint32_t j = d + 1; j < DIM_NUM; j++) {
                s *= dimSelf[j];
            }
            strideSelf[d] = (dimSelf[d] == 1 && dimOut[d] != 1) ? 0 : s;
            s = 1;
            for (uint32_t j = d + 1; j < DIM_NUM; j++) {
                s *= dimOther[j];
            }
            strideOther[d] = (dimOther[d] == 1 && dimOut[d] != 1) ? 0 : s;
        }

        this->perCoreNum = perCoreNum;
        blockId = GetBlockIdx();
        // 本 core 负责的输出元素区间 [startIdx, startIdx + count)
        startIdx = blockId * perCoreNum;
        count = (startIdx + perCoreNum <= totalLen) ? perCoreNum : (totalLen - startIdx);

        pipe.InitBuffer(selfBuf, 1, RoundUpBytes(selfNumel));
        pipe.InitBuffer(otherBuf, 1, RoundUpBytes(otherNumel));
        pipe.InitBuffer(outBuf, 1, RoundUpBytes(perCoreNum));
    }

    __aicore__ inline void Process()
    {
        if (count == 0) {
            return;
        }
        CopyIn();
        Compute();
        CopyOut();
    }

private:
    __aicore__ inline uint32_t RoundUpBytes(uint32_t numElements)
    {
        uint32_t bytes = numElements * sizeof(half);
        return (bytes + 31) / 32 * 32;
    }

    __aicore__ inline void CopyIn()
    {
        LocalTensor<half> selfLocal = selfBuf.Get<half>();
        LocalTensor<half> otherLocal = otherBuf.Get<half>();
        // 输入在 GM 中为 ND 连续存储，整表拷入 UB，broadcast 关系在索引时处理
        DataCopy(selfLocal, selfGm, selfNumel);
        DataCopy(otherLocal, otherGm, otherNumel);
        this->selfLocal = selfLocal;
        this->otherLocal = otherLocal;
    }

    __aicore__ inline int32_t GcdInt(int32_t a, int32_t b)
    {
        if (a < 0) {
            a = -a;
        }
        if (b < 0) {
            b = -b;
        }
        while (b != 0) {
            int32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<half> outLocal = outBuf.Get<half>();
        for (uint32_t i = 0; i < count; i++) {
            uint64_t idx = static_cast<uint64_t>(startIdx) + i;
            // 由输出线性下标分解出 4 维下标
            uint64_t n1 = idx % dimOut[3];
            uint64_t t = idx / dimOut[3];
            uint64_t n2 = t % dimOut[2];
            t /= dimOut[2];
            uint64_t n3 = t % dimOut[1];
            t /= dimOut[1];
            uint64_t n4 = t;
            // 按输入步长（broadcast 维步长为 0）得到输入线性下标
            uint64_t selfIdx = n4 * strideSelf[0] + n3 * strideSelf[1] +
                               n2 * strideSelf[2] + n1 * strideSelf[3];
            uint64_t otherIdx = n4 * strideOther[0] + n3 * strideOther[1] +
                                n2 * strideOther[2] + n1 * strideOther[3];
            int32_t a = static_cast<int32_t>(selfLocal.GetValue(selfIdx));
            int32_t b = static_cast<int32_t>(otherLocal.GetValue(otherIdx));
            outLocal.SetValue(i, static_cast<half>(GcdInt(a, b)));
        }
        this->outLocal = outLocal;
    }

    __aicore__ inline void CopyOut()
    {
        // GM 写入按 32B 对齐，尾部补齐部分不超过张量末尾（perCoreNum 已向上取整对齐）
        DataCopy(outGm[startIdx], outLocal, count);
    }

private:
    TPipe pipe;
    GlobalTensor<half> selfGm;
    GlobalTensor<half> otherGm;
    GlobalTensor<half> outGm;
    TBuf<TPosition::VECCALC> selfBuf;
    TBuf<TPosition::VECCALC> otherBuf;
    TBuf<TPosition::VECCALC> outBuf;
    LocalTensor<half> selfLocal;
    LocalTensor<half> otherLocal;
    LocalTensor<half> outLocal;

    uint32_t totalLen = 0;
    uint32_t perCoreNum = 1;
    uint32_t selfNumel = 0;
    uint32_t otherNumel = 0;
    uint32_t dimSelf[DIM_NUM] = {1, 1, 1, 1};
    uint32_t dimOther[DIM_NUM] = {1, 1, 1, 1};
    uint32_t dimOut[DIM_NUM] = {1, 1, 1, 1};
    uint32_t strideSelf[DIM_NUM] = {1, 1, 1, 1};
    uint32_t strideOther[DIM_NUM] = {1, 1, 1, 1};
    uint32_t strideOut[DIM_NUM] = {1, 1, 1, 1};

    uint64_t startIdx = 0;
    uint32_t blockId = 0;
    uint32_t count = 0;
};

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, tilingData.totalLen, tilingData.perCoreNum,
            tilingData.selfNumel, tilingData.otherNumel,
            tilingData.dimSelf, tilingData.dimOther, tilingData.dimOut);
    op.Process();
}
