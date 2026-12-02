/**
 * @file gcd123.cpp
 * @brief Gcd123 算子 Kernel 侧实现
 *
 * 算法说明：
 * 1. Host 侧已将输出 shape 推导为 self / other Broadcast 后的 shape，并下发射广播步长；
 * 2. Kernel 将 self、other 整体搬入 UB，按输出的扁平索引反推 4 维坐标，
 *    再结合广播步长定位 self / other 的元素，逐一计算最大公约数（辗转相除法）；
 * 3. float16 数据在标量侧转换为 float 进行整数化的辗转相除，结果写回 UB 后搬出。
 *
 * 约束：self / other 张量整体需可放入 AI Core 的 UB（示例工程按此假设实现）。
 */
#include "kernel_operator.h"
#include "gcd123_tiling.h"

using namespace AscendC;

constexpr uint32_t GCD123_MAX_DIM = GCD123_DIM_NUM;

class KernelGcd123 {
public:
    __aicore__ KernelGcd123() {}

    __aicore__ void Init(GM_ADDR selfGm, GM_ADDR otherGm, GM_ADDR outGm, const Gcd123TilingData &td)
    {
        selfGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(selfGm));
        otherGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(otherGm));
        outGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outGm));

        totalNum = td.totalNum;
        blockDim = td.blockDim;
        uint32_t selfTotal = 1;
        uint32_t otherTotal = 1;
        for (uint32_t d = 0; d < GCD123_MAX_DIM; ++d) {
            selfDims[d] = td.selfDims(d);
            otherDims[d] = td.otherDims(d);
            selfStrides[d] = td.selfStrides(d);
            otherStrides[d] = td.otherStrides(d);
            selfTotal *= selfDims[d];
            otherTotal *= otherDims[d];
        }

        uint32_t selfBytes = selfTotal * sizeof(half);
        uint32_t otherBytes = otherTotal * sizeof(half);
        pipe.InitBuffer(inQueueSelf, 1, selfBytes);
        pipe.InitBuffer(inQueueOther, 1, otherBytes);
        pipe.InitBuffer(outQueue, 1, totalNum * sizeof(half));
    }

    __aicore__ void Process()
    {
        // 多核按扁平索引均分输出元素
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();
        uint32_t perCore = (totalNum + blockNum - 1) / blockNum;
        start = blockIdx * perCore;
        end = start + perCore;
        if (end > totalNum) {
            end = totalNum;
        }
        if (start >= end) {
            return;
        }

        CopyIn();
        Compute();
        CopyOut();
    }

private:
    __aicore__ void CopyIn()
    {
        LocalTensor<half> selfUb = inQueueSelf.AllocTensor<half>();
        LocalTensor<half> otherUb = inQueueOther.AllocTensor<half>();
        DataCopyExtParams selfParams{1, selfDimsBytes(), 0, 0};
        DataCopyExtParams otherParams{1, otherDimsBytes(), 0, 0};
        DataCopyPad(selfUb, selfGlobal, selfParams);
        DataCopyPad(otherUb, otherGlobal, otherParams);
        inQueueSelf.EnQue(selfUb);
        inQueueOther.EnQue(otherUb);

        selfUb = inQueueSelf.DeQue<half>();
        otherUb = inQueueOther.DeQue<half>();
        selfUbTensor = selfUb;
        otherUbTensor = otherUb;
        inQueueSelf.FreeTensor(selfUb);
        inQueueOther.FreeTensor(otherUb);
    }

    // 辗转相除法求最大公约数（浮点整数化实现）
    __aicore__ float GcdFloat(float a, float b) const
    {
        if (a < 0.0f) {
            a = -a;
        }
        if (b < 0.0f) {
            b = -b;
        }
        // gcd(0, b) = b, gcd(a, 0) = a；循环本身即可覆盖
        while (b >= 1.0f) {
            float quotient = a / b;
            float remainder = a - b * static_cast<float>(static_cast<int32_t>(quotient));
            a = b;
            b = remainder;
        }
        return a;
    }

    __aicore__ void Compute()
    {
        LocalTensor<half> outUb = outQueue.AllocTensor<half>();
        // 输出各维连续步长（元素个数）
        uint32_t outStrides[GCD123_MAX_DIM] = {1, 1, 1, 1};
        for (int32_t d = GCD123_MAX_DIM - 2; d >= 0; --d) {
            outStrides[d] = outStrides[d + 1] * outDims(d);
        }

        for (uint32_t i = start; i < end; ++i) {
            // 扁平索引 -> 4 维坐标 -> self / other 的广播索引
            uint32_t remain = i;
            uint32_t selfIndex = 0;
            uint32_t otherIndex = 0;
            for (uint32_t d = 0; d < GCD123_MAX_DIM; ++d) {
                uint32_t coord = remain / outStrides[d];
                remain -= coord * outStrides[d];
                selfIndex += coord * selfStrides[d];
                otherIndex += coord * otherStrides[d];
            }
            float a = static_cast<float>(selfUbTensor.GetValue(selfIndex));
            float b = static_cast<float>(otherUbTensor.GetValue(otherIndex));
            outUb.SetValue(i - start, static_cast<half>(GcdFloat(a, b)));
        }
        outQueue.EnQue(outUb);
    }

    __aicore__ void CopyOut()
    {
        LocalTensor<half> outUb = outQueue.DeQue<half>();
        DataCopyExtParams outParams{1, (end - start) * sizeof(half), 0, 0};
        DataCopyPad(outGlobal, outUb, outParams);
        outQueue.FreeTensor(outUb);
    }

    __aicore__ uint32_t selfDimsBytes() const
    {
        uint32_t total = 1;
        for (uint32_t d = 0; d < GCD123_MAX_DIM; ++d) {
            total *= selfDims[d];
        }
        return total * sizeof(half);
    }

    __aicore__ uint32_t otherDimsBytes() const
    {
        uint32_t total = 1;
        for (uint32_t d = 0; d < GCD123_MAX_DIM; ++d) {
            total *= otherDims[d];
        }
        return total * sizeof(half);
    }

    __aicore__ uint32_t outDims(uint32_t d) const
    {
        // 输出 shape 与输入满足广播关系：各维取两者的最大值
        uint32_t dimSelf = selfDims[d];
        uint32_t dimOther = otherDims[d];
        return dimSelf == 1 ? dimOther : dimSelf;
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueueSelf;
    TQue<QuePosition::VECIN, 1> inQueueOther;
    TQue<QuePosition::VECOUT, 1> outQueue;
    GlobalTensor<half> selfGlobal;
    GlobalTensor<half> otherGlobal;
    GlobalTensor<half> outGlobal;
    LocalTensor<half> selfUbTensor;
    LocalTensor<half> otherUbTensor;

    uint32_t totalNum = 0;
    uint32_t blockDim = 1;
    uint32_t start = 0;
    uint32_t end = 0;
    uint32_t selfDims[GCD123_MAX_DIM] = {1, 1, 1, 1};
    uint32_t otherDims[GCD123_MAX_DIM] = {1, 1, 1, 1};
    uint32_t selfStrides[GCD123_MAX_DIM] = {0, 0, 0, 0};
    uint32_t otherStrides[GCD123_MAX_DIM] = {0, 0, 0, 0};
};

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling)
{
    GET_TILING_DATA(td, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, td);
    op.Process();
}
