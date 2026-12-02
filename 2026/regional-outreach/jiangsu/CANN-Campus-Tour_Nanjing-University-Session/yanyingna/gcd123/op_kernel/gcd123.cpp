#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}
    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                uint32_t totalNum,
                                uint32_t selfShape[4], uint32_t otherShape[4],
                                uint32_t outShape[4],
                                uint32_t blockLength, uint32_t tileLength)
    {
        this->totalNum = totalNum;
        this->blockLength = blockLength;
        this->tileLength = tileLength;
        for (int i = 0; i < 4; i++) {
            this->selfShape[i] = selfShape[i];
            this->otherShape[i] = otherShape[i];
            this->outShape[i] = outShape[i];
        }

        selfGM.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(self), totalNum);
        otherGM.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(other), totalNum);
        outGM.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out), totalNum);

        pipe.InitBuffer(inQueueSelf, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueOther, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueue, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        // 本核处理起始元素下标（按 blockIdx 划分）
        int64_t start = static_cast<int64_t>(GetBlockIdx()) * blockLength;
        int64_t end = start + blockLength;
        if (end > totalNum) {
            end = totalNum;
        }
        if (start >= totalNum) {
            return;
        }

        int64_t loopCount = (end - start + tileLength - 1) / tileLength;
        for (int64_t i = 0; i < loopCount; i++) {
            int64_t offset = start + i * tileLength;
            int64_t count = end - offset;
            if (count > tileLength) {
                count = tileLength;
            }
            Compute(offset, count);
        }
    }

private:
    // 将输出一维下标映射到各输入的 4 维广播下标
    __aicore__ inline int64_t MapToInput(const uint32_t inShape[4], int64_t flatIdx)
    {
        int64_t d3 = outShape[3];
        int64_t d2 = outShape[2] * d3;
        int64_t d1 = outShape[1] * d2;

        int64_t i0 = flatIdx / d1; flatIdx %= d1;
        int64_t i1 = flatIdx / d2; flatIdx %= d2;
        int64_t i2 = flatIdx / d3;
        int64_t i3 = flatIdx % d3;

        // 该维度为 1 时广播复用，下标取 0
        int64_t s0 = (inShape[0] == 1) ? 0 : i0;
        int64_t s1 = (inShape[1] == 1) ? 0 : i1;
        int64_t s2 = (inShape[2] == 1) ? 0 : i2;
        int64_t s3 = (inShape[3] == 1) ? 0 : i3;
        return (((s0 * inShape[1] + s1) * inShape[2] + s2) * inShape[3] + s3);
    }

    // 辗转相除法求最大公约数（half 转整数计算，保证结果为整数）
    __aicore__ inline int64_t GcdInt(int64_t a, int64_t b)
    {
        if (a < 0) a = -a;
        if (b < 0) b = -b;
        while (b != 0) {
            int64_t r = a % b;
            a = b;
            b = r;
        }
        return a;
    }

    __aicore__ inline void Compute(int64_t offset, int64_t count)
    {
        LocalTensor<half> selfLocal = inQueueSelf.AllocTensor<half>();
        LocalTensor<half> otherLocal = inQueueOther.AllocTensor<half>();
        LocalTensor<half> outLocal = outQueue.AllocTensor<half>();

        // 广播搬运：按下标映射逐元素从 GM 搬入 UB
        for (int64_t i = 0; i < count; i++) {
            int64_t outFlat = offset + i;
            selfLocal.SetValue(i, selfGM.GetValue(MapToInput(selfShape, outFlat)));
            otherLocal.SetValue(i, otherGM.GetValue(MapToInput(otherShape, outFlat)));
        }

        inQueueSelf.EnQue(selfLocal);
        inQueueOther.EnQue(otherLocal);
        inQueueSelf.DeQue<half>();
        inQueueOther.DeQue<half>();

        // 逐元素求 GCD
        for (int64_t i = 0; i < count; i++) {
            half selfV = selfLocal.GetValue(i);
            half otherV = otherLocal.GetValue(i);
            int64_t a = static_cast<int64_t>(selfV);
            int64_t b = static_cast<int64_t>(otherV);
            int64_t g = GcdInt(a, b);
            outLocal.SetValue(i, static_cast<half>(g));
        }

        outQueue.EnQue<half>(outLocal);
        outQueue.DeQue<half>();

        // 结果写回 GM（out 连续，按对齐块拷贝）
        if (count == tileLength) {
            DataCopy(outGM[offset], outLocal, static_cast<uint32_t>(count));
        } else {
            // 尾块：先拷到本地再按元素写回，避免越界
            DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint16_t>(count * sizeof(half));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopy(outGM[offset], outLocal, copyParams);
        }

        inQueueSelf.FreeTensor(selfLocal);
        inQueueOther.FreeTensor(otherLocal);
        outQueue.FreeTensor(outLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueSelf;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueOther;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<half> selfGM;
    GlobalTensor<half> otherGM;
    GlobalTensor<half> outGM;

    uint32_t selfShape[4];
    uint32_t otherShape[4];
    uint32_t outShape[4];
    uint32_t totalNum;
    uint32_t blockLength;
    uint32_t tileLength;
};

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling, optiling::Gcd123TilingData);
    KernelGcd123 op;
    uint32_t sShape[4];
    uint32_t oShape[4];
    uint32_t dShape[4];
    sShape[0] = tilingData.get_selfShape0(); sShape[1] = tilingData.get_selfShape1();
    sShape[2] = tilingData.get_selfShape2(); sShape[3] = tilingData.get_selfShape3();
    oShape[0] = tilingData.get_otherShape0(); oShape[1] = tilingData.get_otherShape1();
    oShape[2] = tilingData.get_otherShape2(); oShape[3] = tilingData.get_otherShape3();
    dShape[0] = tilingData.get_outShape0(); dShape[1] = tilingData.get_outShape1();
    dShape[2] = tilingData.get_outShape2(); dShape[3] = tilingData.get_outShape3();
    op.Init(self, other, out, tilingData.get_totalNum(), sShape, oShape, dShape,
            tilingData.get_blockLength(), tilingData.get_tileLength());
    op.Process();
}
